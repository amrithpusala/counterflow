"""Autoregressive generation of event streams from EventGPT, decoded against a live book."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch

from counterflow.book import Book, EventType
from counterflow.model import EventGPT, conditional_masks, field_mask
from counterflow.tokenizer import Simulator, Tokenizer

NEG_INF = float("-inf")


@dataclass
class ConstraintStats:
    constrained_events: int = 0  # INC/DEC/DEL sampled under the book mask
    dt_forced_same: int = 0  # level only valid against the current message's reference
    dt_forced_new: int = 0  # level only valid if this event starts a new message
    fallback: int = 0  # no valid level (empty side or no reference): left unconstrained


class LevelConstraint:
    """Book-constrained sampling for one stream: an INC/DEC/DEL may only name a level that
    exists on its side of the live book.

    An event's level is measured against the reference book, and which reference applies
    depends on its dt token, which comes *after* the level tokens: dt == 0 keeps the current
    message's reference (A); dt > 0 starts a new message whose reference is the book right now
    (B). So the first level token may be any token valid under A or B, the second any token
    that completes a valid level under a reference still possible, and dt is then restricted
    to the references the chosen level is valid under.
    """

    def __init__(self, sim: Simulator) -> None:
        self.sim = sim
        self.stats = ConstraintStats()
        self.cands: list[tuple[str, np.ndarray, np.ndarray]] = []  # (ref, first, second)
        self.first: int | None = None
        self.feasible: set[str] = set()

    def begin(self, prefix: tuple[int, ...]) -> np.ndarray | None:
        """Allowed first level tokens for an event whose prefix tokens are `prefix`."""
        sim = self.sim
        lay = sim.tok.layout
        self.cands, self.feasible, self.first = [], set(), None
        etype, side = lay.prefix_kind(prefix)
        if etype == EventType.ADD:
            return None
        prices = np.fromiter(sim.book.sides[side].keys(), dtype=np.int64)
        bb_b, ba_b, rm_side, rm_lo, rm_hi = sim.ref_if_new_group()
        refs = []
        if sim.ref[0] is not None and sim.ref[1] is not None:
            refs.append(("same", sim.ref[0], sim.ref[1], prices))
        if bb_b is not None and ba_b is not None:
            gone = (prices >= rm_lo) & (prices <= rm_hi) if side == rm_side else np.zeros(
                len(prices), bool)
            refs.append(("new", bb_b, ba_b, prices[~gone]))
        for name, bb, ba, pr in refs:
            if len(pr):
                a, b = lay.level_pair(lay.price_offsets(pr, side, bb, ba, sim.tok.tick))
                self.cands.append((name, a, b))
        if not self.cands:
            self.stats.fallback += 1
            return None
        self.stats.constrained_events += 1
        return np.unique(np.concatenate([a for _, a, _ in self.cands]))

    def second(self, first: int) -> np.ndarray | None:
        if not self.cands:
            return None
        self.first = first
        return np.unique(np.concatenate([b[a == first] for _, a, b in self.cands]))

    def dt_rule(self, second: int) -> str | None:
        """'same' (dt must be 0), 'new' (dt must be > 0) or None (either)."""
        if not self.cands:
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
             constrain: bool = False) -> GenResult:
    """Run n_streams independent continuations of `prompt` (event-aligned tokens) until each
    stream's simulated time passes start_ts + horizon_ns (or max_tokens).

    constrain: mask INC/DEC/DEL level tokens to levels that exist in each stream's live book
    (see LevelConstraint). Each stream's book is then updated after every event."""
    if constrain:
        return _generate_constrained(model, tok, prompt, book, start_ts, horizon_ns, n_streams,
                                     seed, temperature, max_tokens, log_every_s)
    tpe = tok.tokens_per_event
    assert len(prompt) % tpe == 0 and model.c.tokens_per_event == tpe
    assert model.c.vocab_size == tok.layout.vocab_size
    dev = next(model.parameters()).device
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    mask = field_mask(tok.layout, dev)
    cond = conditional_masks(tok.layout, dev)
    sims = [Simulator(tok, copy.deepcopy(book), start_ts, seed=seed + i) for i in range(
        n_streams)]
    caches: list[dict[str, torch.Tensor]] = [{} for _ in model.blocks]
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
        m = mask[field]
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
                          temperature: float, max_tokens: int,
                          log_every_s: float) -> GenResult:
    lay = tok.layout
    tpe = tok.tokens_per_event
    assert len(prompt) % tpe == 0 and model.c.tokens_per_event == tpe
    assert model.c.vocab_size == lay.vocab_size
    dev = next(model.parameters()).device
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    mask = field_mask(lay, dev)
    cond = conditional_masks(lay, dev)
    sims = [Simulator(tok, copy.deepcopy(book), start_ts, seed=seed + i, constrained=True)
            for i in range(n_streams)]
    cons = [LevelConstraint(s) for s in sims]
    caches: list[dict[str, torch.Tensor]] = [{} for _ in model.blocks]
    logits = None
    for i, t in enumerate(torch.from_numpy(prompt[-model.c.ctx :]).to(dev)):
        logits = model.step(t.expand(n_streams), i % tpe, caches)
    assert logits is not None
    p1, p2 = lay.level_pos
    dt_pos = tpe - 1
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
        if field in (p1, p2, dt_pos):
            extra = torch.zeros(n_streams, vocab)
            for b in range(n_streams):
                if done[b]:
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
        logits = model.step(nxt, field, caches)
        steps += 1
        toks = nxt.cpu().tolist()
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
                      f"slowest stream at {prog:.0%} (constrained)", flush=True)
    return GenResult(sims, [np.asarray(o, dtype=np.int64) for o in out], time.time() - t0,
                     steps, [c.stats for c in cons])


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
                  horizon_ns: int, seed: int) -> Simulator:
    """Decode a finished token stream (e.g. from the Hawkes baseline)."""
    sim = Simulator(tok, copy.deepcopy(book), start_ts, seed=seed)
    end = start_ts + horizon_ns
    for row in tokens.reshape(-1, tok.tokens_per_event):
        sim.step(row)
        if sim.ts >= end:
            break
    return sim
