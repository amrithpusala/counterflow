"""Batched, KV-cached rollouts under the book mask, with a counterfactual order injected.

`rollout` runs n streams ("pairs") from one prompt and one starting book. With an `Order`,
each stream forks when its simulated time first reaches the order's time. The fork copies
that stream's KV cache, book and RNG state into a new batch row. The order is applied to the
fork's book exactly (integer sizes and prices), and its events are fed to the model as
ordinary event tokens. The original row runs on as if nothing happened. Both arms of a pair
share every event before the fork, so `order - base` is a paired counterfactual difference.

Sampling is Gumbel-max with one torch.Generator per stream. A stream's draws don't depend on
which other rows share the batch, so forks and finished streams leaving the batch don't
reseed anyone else.

The masks and the decoder are the ones in counterflow.generate and counterflow.tokenizer.
Every decoder repair is counted in each stream's `SimStats` and `ConstraintStats`.

A model with the spread or activity input (`ModelConfig.n_spread`, `n_activity`) gets them as
in `generate`: the prompt's from `prompt_spread` and `history_ts`; each stream then tracks
its own, and a fork copies them. The order's events count as one message measured against
the book just before it.
"""

from __future__ import annotations

import copy
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import polars as pl
import torch
from opentelemetry import trace

from counterflow.book import ASK, BID, Book
from counterflow.generate import ConstraintStats, LevelConstraint, _ref_spread_bucket
from counterflow.model import EventGPT, conditional_masks, field_mask
from counterflow.tokenizer import (
    MASKS,
    Activity,
    SimStats,
    Simulator,
    Tokenizer,
    activity_per_event,
)

NEG_INF = float("-inf")
_tracer = trace.get_tracer(__name__)


@dataclass(frozen=True)
class Order:
    """A hypothetical order. side BID buys (walks the asks), ASK sells (walks the bids).
    price None is a market order: it walks the opposite side without a limit and never rests.
    A limit order takes every opposite level at or through its price, and the remainder rests
    as a level at its price. Prices and sizes are fixed-point at 1e-8."""

    side: int
    size: int
    ts_ns: int
    price: int | None = None

    @property
    def sign(self) -> int:
        return 1 if self.side == BID else -1


@dataclass
class Fill:
    """What the order did to the book it met."""

    ts_ns: int  # exchange time the order was applied at
    filled: int = 0  # size taken from the opposite side
    notional: int = 0  # sum of price * qty (exact; scale 1e-16)
    levels_hit: int = 0  # opposite levels the order touched
    rested: int = 0  # size left resting at the limit price
    tokens: int = 0  # event tokens fed to the model for the order (0 if the book was one-sided)
    mid2_before: int | None = None  # 2 * mid of the book the order met (None if one-sided)
    mid2_after: int | None = None  # 2 * mid right after the order's own updates

    def avg_price(self) -> int | None:
        """Average fill price, fixed-point (rounded down)."""
        return self.notional // self.filled if self.filled else None


def order_events(book: Book, order: Order) -> tuple[list[tuple[int, int, int]], Fill]:
    """The book updates (side, price, new absolute size) an order makes, in canonical order
    (removals, then the partial fill, then the resting remainder). The book isn't changed."""
    if order.size <= 0:
        raise ValueError("order size must be positive")
    opp = book.sides[1 - order.side]
    levels = list(opp.items()) if order.side == BID else list(reversed(opp.items()))
    fill = Fill(ts_ns=order.ts_ns)
    out: list[tuple[int, int, int]] = []
    left = order.size
    for p, s in levels:
        p, s = int(p), int(s)
        if left == 0:
            break
        if order.price is not None and (p > order.price if order.side == BID
                                        else p < order.price):
            break
        q = min(left, s)
        left -= q
        fill.filled += q
        fill.notional += p * q
        fill.levels_hit += 1
        out.append((1 - order.side, p, s - q))
    if left and order.price is not None:
        out.append((order.side, order.price, book.size_at(order.side, order.price) + left))
        fill.rested = left
    return out, fill


class _Sim(Simulator):
    def apply_order(self, order: Order, ts: int) -> tuple[pl.DataFrame | None, int, Fill]:
        """Apply `order` exactly as a new message at time ts. Returns the order's events as a
        replay frame (None if the reference book is one-sided, so it can't be tokenized),
        the time before the message, and the fill."""
        self.close_group()
        prev_ts = self.ts
        self.ts = ts
        self.ref = (self.book.best_bid(), self.book.best_ask())
        bb, ba = self.ref
        evs, fill = order_events(self.book, order)
        fill.ts_ns = ts
        fill.mid2_before = self.book.mid2()
        cols: dict[str, list[int]] = {k: [] for k in ("ts_ns", "side", "price", "size", "type",
                                                       "delta", "mid2", "spread")}
        for side, price, size in evs:
            etype, delta = self.book.apply(side, price, size)
            self._emit(side, price, size)
            if bb is not None and ba is not None:
                for k, v in zip(cols, (ts, side, price, size, int(etype), delta, bb + ba,
                                       ba - bb), strict=True):
                    cols[k].append(v)
        fill.mid2_after = self.book.mid2()
        frame = (pl.DataFrame(cols, schema={k: pl.Int64 for k in cols})
                 if cols["ts_ns"] else None)
        return frame, prev_ts, fill


@dataclass
class Stream:
    pair: int
    arm: str  # "base" or "order"
    sim: _Sim
    cons: LevelConstraint | None
    gen: torch.Generator
    tokens: list[int] = field(default_factory=list)
    fill: Fill | None = None
    fork_at: int | None = None  # tokens shared with the base arm (order arm only)
    done: bool = False
    _cur: list[int] = field(default_factory=list)
    _rule: str | None = None
    _forced: deque[int] = field(default_factory=deque)
    _forced_sp: deque[int] = field(default_factory=deque)  # spread buckets of _forced
    _forcing: bool = False
    act: Activity | None = None  # trailing message size (activity input)
    _sp: int = 0  # spread and activity inputs of the event being sampled
    _ac: int = 0

    @property
    def stats(self) -> SimStats:
        return self.sim.stats

    @property
    def constraint(self) -> ConstraintStats | None:
        return self.cons.stats if self.cons is not None else None


@dataclass
class RolloutResult:
    base: list[Stream]  # one per pair
    order: list[Stream | None]  # the pair's fork; None without an order or if it never forked
    start_ts: int
    end_ts: int
    steps: int  # sampling steps (one token for every live row)
    seconds: float
    truncated: bool  # max_tokens reached before every stream reached end_ts
    missed: int = 0  # pairs whose stream jumped past the horizon before the order's time


def snapshot_prompt(tok: Tokenizer, book: Book, ts: int, max_events: int) -> np.ndarray:
    """A prompt for a cold start (no recent events): the snapshot's levels as one message of
    ADDs measured against the snapshot itself, deepest first so the touch comes last. The
    model never saw such a message in training; it only seeds the cache. A real prompt
    (recent events) is better whenever one is available."""
    return tok.encode(snapshot_frame(book, ts, max_events))


def snapshot_frame(book: Book, ts: int, max_events: int) -> pl.DataFrame:
    """The replay frame `snapshot_prompt` encodes (for its spread and activity inputs:
    `Tokenizer.encode_spread` and its ts_ns)."""
    bb, ba = book.best_bid(), book.best_ask()
    if bb is None or ba is None:
        raise ValueError("book must have both sides")
    rows = [(abs(p - (bb if side == BID else ba)), side, int(p), int(s))
            for side in (BID, ASK) for p, s in book.sides[side].items()]
    rows.sort(key=lambda r: (-r[0], r[1]))
    rows = rows[-max_events:]
    n = len(rows)
    frame = pl.DataFrame({
        "ts_ns": [ts] * n, "side": [r[1] for r in rows], "price": [r[2] for r in rows],
        "size": [r[3] for r in rows], "type": [0] * n, "delta": [r[3] for r in rows],
        "mid2": [bb + ba] * n, "spread": [ba - bb] * n}, schema={k: pl.Int64 for k in (
            "ts_ns", "side", "price", "size", "type", "delta", "mid2", "spread")})
    return frame


def _gumbel(n: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    u = torch.rand(n, generator=gen, device=device).clamp_(1e-10, 1.0 - 1e-7)
    return -torch.log(-torch.log(u))


@torch.no_grad()
def rollout(model: EventGPT, tok: Tokenizer, prompt: np.ndarray, book: Book, start_ts: int,
            horizon_ns: int, n_streams: int, seed: int, *, temperature: float = 1.0,
            mask: str = "full", order: Order | None = None, max_tokens: int = 2_000_000,
            prompt_spread: np.ndarray | None = None, history_ts: np.ndarray | None = None,
            tracer: trace.Tracer | None = None) -> RolloutResult:
    """Run n_streams continuations of `prompt` (event-aligned tokens) until each stream's
    simulated time reaches start_ts + horizon_ns, forking each one at `order.ts_ns`.

    max_tokens caps sampling steps (every step samples one token for every live row).
    prompt_spread: per-token spread buckets of the prompt (`Tokenizer.encode_spread`), needed
    when the model has the spread input. history_ts: times of the real events the prompt ends
    with (at least the prompt's), needed when it has the activity input."""
    tr = tracer or _tracer
    lay = tok.layout
    tpe = tok.tokens_per_event
    if mask not in MASKS:
        raise ValueError(f"mask must be one of {MASKS}")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if len(prompt) == 0 or len(prompt) % tpe:
        raise ValueError("prompt must be a non-empty whole number of events")
    if model.c.tokens_per_event != tpe or model.c.vocab_size != lay.vocab_size:
        raise ValueError("model and tokenizer layouts differ")
    end = start_ts + horizon_ns
    if order is not None and not start_ts <= order.ts_ns < end:
        raise ValueError("order time must be inside [start, start + horizon)")
    use_sp, use_act = model.spread is not None, model.activity is not None
    if (use_sp or use_act) and (mask == "none" or lay.dt_pos != 0):
        raise ValueError("the spread and activity inputs need a dt-first layout and a book mask")
    n_prompt = min(len(prompt), model.c.ctx)
    if use_sp and (prompt_spread is None or len(prompt_spread) < n_prompt):
        raise ValueError("this model has the spread input: pass prompt_spread")
    if use_act and (history_ts is None or len(history_ts) < n_prompt // tpe):
        raise ValueError("this model has the activity input: pass history_ts")
    dev = next(model.parameters()).device
    model.eval()
    vocab = lay.vocab_size
    fmask = field_mask(lay, dev)
    cond = conditional_masks(lay, dev)
    p1, p2 = lay.level_pos
    dt_pos = lay.dt_pos
    constrained = mask != "none"
    t0 = time.time()

    with tr.start_as_current_span("rollout.prime") as span:
        p = prompt[-model.c.ctx :]
        span.set_attribute("prompt_tokens", len(p))
        sp_p = (torch.from_numpy(np.ascontiguousarray(prompt_spread[-len(p):])).to(dev)
                if use_sp and prompt_spread is not None else None)
        ac_p = (torch.from_numpy(np.repeat(activity_per_event(history_ts)[-(len(p) // tpe):],
                                           tpe)).to(dev)
                if use_act and history_ts is not None else None)
        caches: list[dict[str, torch.Tensor]] = [{} for _ in model.blocks]
        logits: torch.Tensor | None = None
        for i, t in enumerate(torch.from_numpy(np.ascontiguousarray(p)).to(dev)):
            # once, then copied to every row
            logits = model.step(t.view(1), i % tpe, caches,
                                sp_p[i].view(1) if sp_p is not None else None,
                                ac_p[i].view(1) if ac_p is not None else None)
        assert logits is not None
        for c in caches:
            c["k"] = c["k"].repeat(n_streams, 1, 1, 1)
            c["v"] = c["v"].repeat(n_streams, 1, 1, 1)
        logits = logits.repeat(n_streams, 1)
        prev = torch.full((n_streams,), int(p[-1]), dtype=torch.long, device=dev)

    def new_stream(i: int) -> Stream:
        sim = _Sim(tok, copy.deepcopy(book), start_ts, seed=seed * 1_000_003 + i, mask=mask)
        g = torch.Generator(device=dev)
        g.manual_seed(seed * 1_000_003 + i)
        return Stream(i, "base", sim, LevelConstraint(sim, mask) if constrained else None, g,
                      act=Activity(history_ts) if use_act and history_ts is not None else None)

    base = [new_stream(i) for i in range(n_streams)]
    forks: list[Stream | None] = [None] * n_streams
    due = [order is not None] * n_streams
    rows = list(base)
    missed = 0

    def fork(s: Stream) -> Stream:
        assert order is not None
        sim = copy.deepcopy(s.sim)
        g = torch.Generator(device=dev)
        g.set_state(s.gen.get_state())
        cons = None
        if s.cons is not None:
            cons = LevelConstraint(sim, mask)
            cons.stats = copy.copy(s.cons.stats)
        o = Stream(s.pair, "order", sim, cons, g, tokens=list(s.tokens), fork_at=len(s.tokens),
                   act=copy.deepcopy(s.act))
        frame, prev_ts, fill = sim.apply_order(order, max(order.ts_ns, s.sim.ts + 1))
        if frame is not None:
            toks = tok.encode(frame, prev_ts=prev_ts)
            o._forced.extend(int(x) for x in toks)
            o._forced_sp.extend(int(x) for x in tok.encode_spread(frame))
            fill.tokens = len(toks)
        o.fill = fill
        return o

    def inject_due() -> None:
        nonlocal logits, prev, missed
        new = []
        for b, s in enumerate(rows):
            if s.arm != "base" or not due[s.pair] or order is None or s.sim.ts < order.ts_ns:
                continue
            due[s.pair] = False
            if s.done:
                missed += 1
                continue
            forks[s.pair] = fork(s)
            new.append(b)
        if new:
            idx = torch.tensor(new, device=dev)
            for c in caches:
                c["k"] = torch.cat([c["k"], c["k"][idx]])
                c["v"] = torch.cat([c["v"], c["v"][idx]])
            assert logits is not None
            logits = torch.cat([logits, logits[idx]])
            prev = torch.cat([prev, prev[idx]])
            rows.extend(forks[rows[b].pair] for b in new)  # type: ignore[misc]

    def drop_done() -> None:
        nonlocal rows, logits, prev
        keep = [b for b, s in enumerate(rows) if not s.done]
        if len(keep) == len(rows):
            return
        idx = torch.tensor(keep, dtype=torch.long, device=dev)
        for c in caches:
            c["k"], c["v"] = c["k"][idx], c["v"][idx]
        assert logits is not None
        logits, prev = logits[idx], prev[idx]
        rows = [rows[b] for b in keep]

    steps = 0
    fld = 0
    with tr.start_as_current_span("rollout.sample") as span:
        inject_due()
        while rows and steps < max_tokens:
            n = len(rows)
            if fld == 0:
                for s in rows:
                    s._forcing = bool(s._forced)
            m = fmask[fld].expand(n, vocab)
            if fld in cond:
                cls, cm = cond[fld]
                m = m + cm[cls[prev]]
            if constrained and (fld in (p1, p2, dt_pos) or fld < p1):
                extra = torch.zeros(n, vocab)
                for b, s in enumerate(rows):
                    if s._forcing:
                        continue
                    assert s.cons is not None
                    if fld < p1:
                        bad = s.cons.prefix_forbidden(tuple(s._cur))
                        if bad:
                            extra[b, bad] = NEG_INF
                        continue
                    if fld == p1:
                        allowed = s.cons.begin(tuple(s._cur))
                    elif fld == p2:
                        allowed = s.cons.second(s._cur[-1])
                    else:
                        allowed = None
                        if s._rule == "same":
                            extra[b, lay.dt0 + 1 :] = NEG_INF
                        elif s._rule == "new":
                            extra[b, lay.dt0] = NEG_INF
                    if allowed is not None:
                        extra[b] = NEG_INF
                        extra[b, torch.from_numpy(allowed)] = 0.0
                m = m + extra.to(dev)
            assert logits is not None
            scores = logits / temperature + m
            noise = torch.stack([_gumbel(vocab, s.gen, dev) for s in rows])
            best = scores.max(dim=-1).values
            if not torch.isfinite(best).all():
                raise RuntimeError(f"no valid token at field {fld}")
            nxt = (scores + noise).argmax(dim=-1)
            forced = [b for b, s in enumerate(rows) if s._forcing]
            if forced:
                nxt[forced] = torch.tensor([rows[b]._forced.popleft() for b in forced],
                                           device=dev)
            sp_t = ac_t = None
            if use_sp or use_act:
                if fld == dt_pos:  # dt chosen: the event's reference book and message are known
                    dts = nxt.cpu().tolist()
                    for b, s in enumerate(rows):
                        new_msg = dts[b] != lay.dt0
                        if use_sp:
                            s._sp = (s._forced_sp.popleft() if s._forcing
                                     else _ref_spread_bucket(s.sim, new_msg))
                        if s.act is not None:
                            s._ac = s.act.push(new_msg)
                elif use_sp:
                    for s in rows:
                        if s._forcing:
                            s._forced_sp.popleft()
                if use_sp:
                    sp_t = torch.tensor([s._sp for s in rows], device=dev)
                if use_act:
                    ac_t = torch.tensor([s._ac for s in rows], device=dev)
            logits = model.step(nxt, fld, caches, sp_t, ac_t)
            prev = nxt
            steps += 1
            toks = nxt.cpu().tolist()
            for b, s in enumerate(rows):
                s._cur.append(toks[b])
                if fld == p2 and s.cons is not None and not s._forcing:
                    s._rule = s.cons.dt_rule(toks[b])
            fld = (fld + 1) % tpe
            if fld == 0:
                for s in rows:
                    if not s._forcing:  # a forced event was applied exactly at the fork
                        s.sim.step(s._cur)
                    s.tokens.extend(s._cur)
                    s._cur, s._rule = [], None
                    if s.sim.ts >= end and not s._forced:
                        s.done = True
                inject_due()
                drop_done()
        span.set_attribute("steps", steps)
        span.set_attribute("streams", n_streams)
    return RolloutResult(base, forks, start_ts, end, steps, time.time() - t0, bool(rows),
                         missed)
