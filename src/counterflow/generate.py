"""Autoregressive generation of event streams from EventGPT, decoded against a live book."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from counterflow.book import ASK, BID, Book, EventType
from counterflow.model import EventGPT, conditional_masks, field_mask
from counterflow.tokenizer import (
    MASKS,
    N_SPREAD,
    Activity,
    Simulator,
    Tokenizer,
    activity_per_event,
    spread_bucket,
)

NEG_INF = float("-inf")


@dataclass
class ConstraintStats:
    constrained_events: int = 0  # events whose level was sampled under the book mask
    dt_forced_same: int = 0  # level only valid against the current message's reference
    dt_forced_new: int = 0  # level only valid if this event starts a new message
    kind_forbidden: int = 0  # events where a kind was masked (DEL of a side's last level)
    fallback: int = 0  # no valid level under any reference: left unconstrained


class LevelConstraint:
    """Book-constrained sampling for one stream.

    mask "levels": an INC/DEC/DEL may only name a level that exists on its side of the live
    book. mask "full" adds: an ADD must name a free price strictly inside the opposite best
    of the live book, and a DEL may not remove the last level on a side. Real events satisfy
    every rule once each message is in canonical order (counterflow.book.replay), so the mask
    never forbids anything a real stream does.

    An event's level is measured against the reference book, and which reference applies
    depends on its dt token, which comes *after* the level tokens: dt == 0 keeps the current
    message's reference ("same"); dt > 0 starts a new message whose reference is the book as
    it is now ("new"). So the first level token may be any token valid under either
    reference, the second any token that completes a valid level under a reference still
    possible, and dt is then restricted to the references the chosen level is valid under.
    """

    def __init__(self, sim: Simulator, mask: str = "full") -> None:
        assert mask in ("levels", "full")
        self.sim = sim
        self.mask = mask
        self.stats = ConstraintStats()
        self.cands: list[tuple[str, np.ndarray, np.ndarray]] = []  # (ref, first, second)
        self.first: int | None = None
        lay = sim.tok.layout
        self.kinds = {(et, sd): dict(lay.kind_tokens(et, sd))
                      for et in (EventType.ADD, EventType.INC, EventType.DEC, EventType.DEL)
                      for sd in (BID, ASK)}
        self.last_kind_pos = max(max(v) for v in self.kinds.values())
        self.dt_first = lay.dt_pos < lay.level_pos[0]  # reference known before the level

    def prefix_forbidden(self, prefix: tuple[int, ...]) -> list[int]:
        """Tokens forbidden at position len(prefix) < level_pos[0] ("full" only): those that
        commit the event to a kind the book can't take."""
        if self.mask != "full":
            return []
        book = self.sim.book
        bad = {(et, sd) for sd in (BID, ASK) for et in (EventType.INC, EventType.DEC,
                                                         EventType.DEL)
               if len(book.sides[sd]) <= (1 if et == EventType.DEL else 0)}
        for sd in (BID, ASK):  # a DEC leaves at least 1 unit, so it needs a level of >= 2
            if (EventType.DEC, sd) not in bad and not (book.arrays(sd)[1] >= 2).any():
                bad.add((EventType.DEC, sd))
        if not bad:
            return []
        pos = len(prefix)
        match = {k: v for k, v in self.kinds.items()
                 if pos in v and all(prefix[q] == t for q, t in v.items() if q < pos)}
        ok = {v[pos] for k, v in match.items() if k not in bad}
        out = sorted({v[pos] for k, v in match.items() if k in bad} - ok)
        if out and pos == self.last_kind_pos:
            self.stats.kind_forbidden += 1
        return out

    def begin(self, prefix: tuple[int, ...]) -> np.ndarray | None:
        """Allowed first level tokens for an event whose prefix tokens are `prefix`."""
        sim = self.sim
        lay = sim.tok.layout
        tick = sim.tok.tick
        self.cands, self.first = [], None
        etype, side = lay.prefix_kind(prefix)
        if etype == EventType.ADD and self.mask != "full":
            return None
        keys, sizes = sim.book.arrays(side)
        if etype == EventType.DEC and self.mask == "full":  # a DEC of a 1-unit level is a no-op
            keys = keys[sizes >= 2]
        bb_b, ba_b, rm_side, rm_lo, rm_hi = sim.ref_if_new_group()
        refs = []
        if sim.ref[0] is not None and sim.ref[1] is not None:
            refs.append(("same", sim.ref[0], sim.ref[1], keys))
        if bb_b is not None and ba_b is not None:
            gone = ((keys >= rm_lo) & (keys <= rm_hi) if side == rm_side
                    else np.zeros(len(keys), bool))
            refs.append(("new", bb_b, ba_b, keys[~gone]))
        if self.dt_first:  # dt already sampled: exactly one reference applies
            want = "new" if prefix[lay.dt_pos] != lay.dt0 else "same"
            refs = [r for r in refs if r[0] == want]
        for name, bb, ba, levels in refs:
            if etype != EventType.ADD:
                if len(levels):
                    a, b = lay.level_pair(lay.price_offsets(levels, side, bb, ba, tick))
                    self.cands.append((name, a, b))
                continue
            a, b = self._add_tokens(side, bb, ba, levels)
            if len(a):
                self.cands.append((name, a, b))
        if not self.cands:
            self.stats.fallback += 1
            return None
        self.stats.constrained_events += 1
        allowed = np.zeros(lay.vocab_size, dtype=bool)
        for _, a, _ in self.cands:
            allowed[a] = True
        return np.flatnonzero(allowed)

    def _add_tokens(self, side: int, bb: int, ba: int,
                    levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Level token pairs of every free, non-crossing ADD price under reference (bb, ba)."""
        sim = self.sim
        lay = sim.tok.layout
        tick = sim.tok.tick
        opp = sim.book.best_ask() if side == BID else sim.book.best_bid()

        def ok(prices: np.ndarray) -> np.ndarray:
            v = prices > 0
            if opp is not None:
                v &= prices < opp if side == BID else prices > opp
            return v

        off, a, b = lay.lossless_table
        prices = lay.price_of(off, side, bb, ba, tick)
        valid = ok(prices)
        if len(levels):
            i = np.minimum(np.searchsorted(levels, prices), len(levels) - 1)
            valid &= levels[i] != prices
        fa, fb = [], []
        for t1, t2, sign, lo, hi in lay.far_table:  # a far bin is valid if any of it is
            ends = lay.price_of(np.array([sign * lo, sign * hi], dtype=np.int64), side, bb, ba,
                                tick)
            if ok(ends).any():
                fa.append(t1)
                fb.append(t2)
        return (np.concatenate([a[valid], np.asarray(fa, dtype=np.int64)]),
                np.concatenate([b[valid], np.asarray(fb, dtype=np.int64)]))

    def second(self, first: int) -> np.ndarray | None:
        if not self.cands:
            return None
        self.first = first
        return np.unique(np.concatenate([b[a == first] for _, a, b in self.cands]))

    def dt_rule(self, second: int) -> str | None:
        """'same' (dt must be 0), 'new' (dt must be > 0) or None (either)."""
        if not self.cands or self.dt_first:
            self.cands = []
            return None
        ok = {name for name, a, b in self.cands if np.any((a == self.first) & (b == second))}
        self.cands = []
        if ok == {"same"}:
            self.stats.dt_forced_same += 1
            return "same"
        if ok == {"new"}:
            self.stats.dt_forced_new += 1
            return "new"
        return None


@dataclass
class GenResult:
    sims: list[Simulator]
    tokens: list[np.ndarray]
    seconds: float
    steps: int
    constraint: list[ConstraintStats] | None = None


@torch.no_grad()
def generate(model: EventGPT, tok: Tokenizer, prompt: np.ndarray, book: Book, start_ts: int,
             horizon_ns: int, n_streams: int, seed: int, temperature: float = 1.0,
             max_tokens: int = 2_000_000, log_every_s: float = 60.0,
             mask: str = "none", prompt_spread: np.ndarray | None = None,
             history_ts: np.ndarray | None = None) -> GenResult:
    """Run n_streams independent continuations of `prompt` (event-aligned tokens) until each
    stream's simulated time passes start_ts + horizon_ns (or max_tokens).

    mask: "none", "levels" (INC/DEC/DEL only name existing levels) or "full" (plus ADDs only
    at free, non-crossing prices, and no DEL of a side's last level); see LevelConstraint.
    With a mask each stream's book is updated after every event.

    prompt_spread: per-token spread buckets of the prompt (Tokenizer.encode_spread), needed
    when the model has the spread feature; generated tokens get theirs from each stream's
    book (masked generation only).

    history_ts: timestamps of the real events the prompt ends with (at least the prompt's),
    needed when the model has the activity feature: they seed each stream's trailing
    events-per-message mean, which generated messages then update."""
    assert mask in MASKS
    if model.activity is not None:
        assert mask != "none" and history_ts is not None and tok.layout.dt_pos == 0, (
            "the activity feature needs a dt-first layout, a book mask and history_ts")
    if model.spread is not None:
        assert mask != "none" and prompt_spread is not None and tok.layout.dt_pos == 0, (
            "the spread feature needs a dt-first layout, a book mask and prompt_spread")
    if mask != "none":
        return _generate_constrained(model, tok, prompt, book, start_ts, horizon_ns, n_streams,
                                     seed, temperature, max_tokens, log_every_s, mask,
                                     prompt_spread, history_ts)
    tpe = tok.tokens_per_event
    assert len(prompt) % tpe == 0 and model.c.tokens_per_event == tpe
    assert model.c.vocab_size == tok.layout.vocab_size
    dev = next(model.parameters()).device
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    fmask = field_mask(tok.layout, dev)
    cond = conditional_masks(tok.layout, dev)
    sims = [Simulator(tok, copy.deepcopy(book), start_ts, seed=seed + i) for i in range(
        n_streams)]
    caches: list[dict[str, Any]] = [{} for _ in model.blocks]
    p = torch.from_numpy(prompt[-model.c.ctx :]).to(dev)
    logits = None
    for i, t in enumerate(p):  # prime the cache; prompt starts at field 0
        logits = model.step(t.expand(n_streams), i % tpe, caches)
    assert logits is not None
    out = [[] for _ in range(n_streams)]  # type: list[list[np.ndarray]]
    done = np.zeros(n_streams, dtype=bool)
    end = start_ts + horizon_ns
    buf: list[torch.Tensor] = []
    t0 = last_log = time.time()
    steps = 0
    field = 0  # prompt is event-aligned, so the next token is field 0
    while not done.all() and steps < max_tokens:
        m = fmask[field]
        if field in cond:  # range depends on the previous token
            cls, cm = cond[field]
            m = m + cm[cls[buf[-1]]]
        probs = torch.softmax(logits / temperature + m, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=g)[:, 0]
        buf.append(nxt)
        logits = model.step(nxt, field, caches)
        field = (field + 1) % tpe
        steps += 1
        if field == 0 and len(buf) >= 120 * tpe:  # decode every 120 events
            _flush(buf, sims, out, done, end, tpe)
            buf = []
            if time.time() - last_log > log_every_s:
                last_log = time.time()
                prog = min((s.ts - start_ts) / horizon_ns for s in sims)
                print(f"  gen {steps:,} tokens, {steps / (last_log - t0):.0f} tok/s, "
                      f"slowest stream at {prog:.0%}", flush=True)
    if buf:
        _flush(buf, sims, out, done, end, tpe)
    return GenResult(sims, [np.concatenate(o) if o else np.empty(0, np.int64) for o in out],
                     time.time() - t0, steps)


@torch.no_grad()
def _generate_constrained(model: EventGPT, tok: Tokenizer, prompt: np.ndarray, book: Book,
                          start_ts: int, horizon_ns: int, n_streams: int, seed: int,
                          temperature: float, max_tokens: int, log_every_s: float,
                          mask_mode: str, prompt_spread: np.ndarray | None = None,
                          history_ts: np.ndarray | None = None) -> GenResult:
    lay = tok.layout
    tpe = tok.tokens_per_event
    assert len(prompt) % tpe == 0 and model.c.tokens_per_event == tpe
    assert model.c.vocab_size == lay.vocab_size
    dev = next(model.parameters()).device
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    mask = field_mask(lay, dev)
    cond = conditional_masks(lay, dev)
    sims = [Simulator(tok, copy.deepcopy(book), start_ts, seed=seed + i, mask=mask_mode)
            for i in range(n_streams)]
    cons = [LevelConstraint(s, mask_mode) for s in sims]
    caches: list[dict[str, Any]] = [{} for _ in model.blocks]
    use_sp = model.spread is not None
    sp_prompt = (torch.from_numpy(prompt_spread[-model.c.ctx :]).to(dev) if use_sp
                 and prompt_spread is not None else None)
    use_act = model.activity is not None
    act_prompt = None
    acts: list[Activity] = []
    if use_act:  # prompt buckets from the real history; each stream then keeps its own mean
        assert history_ts is not None
        n_ev = min(len(prompt), model.c.ctx) // tpe
        assert len(history_ts) >= n_ev
        act_prompt = torch.from_numpy(np.repeat(activity_per_event(history_ts)[-n_ev:], tpe)
                                      ).to(dev)
        acts = [Activity(history_ts) for _ in range(n_streams)]
    logits = None
    for i, t in enumerate(torch.from_numpy(prompt[-model.c.ctx :]).to(dev)):
        sp = sp_prompt[i].expand(n_streams) if sp_prompt is not None else None
        ac = act_prompt[i].expand(n_streams) if act_prompt is not None else None
        logits = model.step(t.expand(n_streams), i % tpe, caches, sp, ac)
    assert logits is not None
    sp_cur = torch.zeros(n_streams, dtype=torch.long, device=dev)  # bucket of the current event
    ac_cur = torch.zeros(n_streams, dtype=torch.long, device=dev)
    p1, p2 = lay.level_pos
    dt_pos = lay.dt_pos
    vocab = lay.vocab_size
    out: list[list[int]] = [[] for _ in range(n_streams)]
    cur: list[list[int]] = [[] for _ in range(n_streams)]
    rules: list[str | None] = [None] * n_streams
    done = np.zeros(n_streams, dtype=bool)
    end = start_ts + horizon_ns
    prev = torch.zeros(n_streams, dtype=torch.long, device=dev)
    t0 = last_log = time.time()
    steps = 0
    field = 0
    while not done.all() and steps < max_tokens:
        m = mask[field].expand(n_streams, vocab)
        if field in cond:
            cls, cm = cond[field]
            m = m + cm[cls[prev]]
        if field in (p1, p2, dt_pos) or field < p1:
            extra = torch.zeros(n_streams, vocab)
            for b in range(n_streams):
                if done[b]:
                    continue
                if field < p1:
                    bad = cons[b].prefix_forbidden(tuple(cur[b]))
                    if bad:
                        extra[b, bad] = NEG_INF
                    continue
                if field == p1:
                    allowed = cons[b].begin(tuple(cur[b]))
                elif field == p2:
                    allowed = cons[b].second(cur[b][-1])
                else:
                    allowed = None
                    rule = rules[b]
                    if rule == "same":
                        extra[b, lay.dt0 + 1 :] = NEG_INF
                    elif rule == "new":
                        extra[b, lay.dt0] = NEG_INF
                if allowed is not None:
                    extra[b] = NEG_INF
                    extra[b, torch.from_numpy(allowed)] = 0.0
            m = m + extra.to(dev)
        probs = torch.softmax(logits / temperature + m, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=g)[:, 0]
        prev = nxt
        toks = nxt.cpu().tolist()
        if use_sp and field == dt_pos:  # dt sampled: the event's reference book is known
            sp_cur = torch.tensor([_ref_spread_bucket(sims[b], toks[b] != lay.dt0)
                                   for b in range(n_streams)], device=dev)
        if use_act and field == dt_pos:  # a new message closes the current one
            ac_cur = torch.tensor([acts[b].push(toks[b] != lay.dt0) for b in range(n_streams)],
                                  device=dev)
        logits = model.step(nxt, field, caches, sp_cur if use_sp else None,
                            ac_cur if use_act else None)
        steps += 1
        for b in range(n_streams):
            cur[b].append(toks[b])
            if field == p2 and not done[b]:
                rules[b] = cons[b].dt_rule(toks[b])
        field = (field + 1) % tpe
        if field == 0:
            for b in range(n_streams):
                if not done[b]:
                    sims[b].step(cur[b])
                    out[b].extend(cur[b])
                    if sims[b].ts >= end:
                        done[b] = True
                cur[b] = []
                rules[b] = None
            if time.time() - last_log > log_every_s:
                last_log = time.time()
                prog = min((s.ts - start_ts) / horizon_ns for s in sims)
                print(f"  gen {steps:,} tokens, {steps / (last_log - t0):.0f} tok/s, "
                      f"slowest stream at {prog:.0%} (mask {mask_mode})", flush=True)
    return GenResult(sims, [np.asarray(o, dtype=np.int64) for o in out], time.time() - t0,
                     steps, [c.stats for c in cons])


def _ref_spread_bucket(sim: Simulator, new_group: bool) -> int:
    """Spread-feature bucket of the reference book of the event being sampled: the current
    reference if it continues the message, else the book a new message would start from."""
    bb, ba = sim.ref_if_new_group()[:2] if new_group else sim.ref
    if bb is None or ba is None:
        return N_SPREAD - 1
    return int(spread_bucket(np.asarray((ba - bb) // sim.tok.tick)))


def _flush(buf: list[torch.Tensor], sims: list[Simulator], out: list[list[np.ndarray]],
           done: np.ndarray, end: int, tpe: int) -> None:
    arr = torch.stack(buf, dim=1).cpu().numpy()  # (B, T)
    for b, sim in enumerate(sims):
        if done[b]:
            continue
        ev = arr[b].reshape(-1, tpe)
        for k, row in enumerate(ev):
            sim.step(row)
            if sim.ts >= end:
                done[b] = True
                ev = ev[: k + 1]
                break
        out[b].append(ev.reshape(-1))


def decode_tokens(tok: Tokenizer, tokens: np.ndarray, book: Book, start_ts: int,
                  horizon_ns: int, seed: int, mask: str = "none") -> Simulator:
    """Decode a finished token stream (e.g. from the Hawkes baseline). mask: see Simulator
    (only how far-bin prices are resolved; tokens are taken as given)."""
    sim = Simulator(tok, copy.deepcopy(book), start_ts, seed=seed, mask=mask)
    end = start_ts + horizon_ns
    for row in tokens.reshape(-1, tok.tokens_per_event):
        sim.step(row)
        if sim.ts >= end:
            break
    return sim
