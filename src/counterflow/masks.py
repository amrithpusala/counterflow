"""Book masks for real event streams: what LevelConstraint would allow at each real event.

Used two ways: (1) as a soundness check, that every real token is allowed (violations == 0),
since the generation mask must never forbid what real streams do; (2) as the masked training
loss, where each level token's softmax only runs over tokens the mask allows, so training and
generation see the same support.

The masks come from replaying the real events against the real book (not from decoding
tokens), so far-bin levels are exact.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import polars as pl
import torch

from counterflow.book import Book
from counterflow.generate import LevelConstraint
from counterflow.tokenizer import Layout, Simulator, Tokenizer

DT_ANY, DT_SAME, DT_NEW = 0, 1, 2


@dataclass
class EventMasks:
    """Per-event masks for the level tokens and dt, over the token stream of one frame.

    row[i] is the row of event i in first/second, or -1 for an unconstrained event.
    first/second are packed bits over the vocab ranges first_range/second_range.
    """

    first_range: tuple[int, int]
    second_range: tuple[int, int]
    row: np.ndarray  # (n_events,) int64
    first: np.ndarray  # (n_rows, ceil(width/8)) uint8
    second: np.ndarray  # (n_rows, ceil(width/8)) uint8
    dt_rule: np.ndarray  # (n_events,) int8: DT_ANY / DT_SAME / DT_NEW
    violations: dict[str, int] = field(default_factory=dict)
    resyncs: int = 0

    def save(self, path: str) -> None:
        np.savez(path, first_range=self.first_range, second_range=self.second_range,
                 row=self.row, first=self.first, second=self.second, dt_rule=self.dt_rule)

    @classmethod
    def load(cls, path: str) -> EventMasks:
        z = np.load(path)
        return cls(tuple(z["first_range"]), tuple(z["second_range"]), z["row"], z["first"],
                   z["second"], z["dt_rule"])


def _pack(allowed: np.ndarray, lo: int, hi: int) -> np.ndarray:
    bits = np.zeros(hi - lo, dtype=bool)
    bits[allowed - lo] = True
    return np.packbits(bits)


def event_masks(tok: Tokenizer, frame: pl.DataFrame, tokens: np.ndarray, book: Book,
                mask: str = "levels", events: pl.DataFrame | None = None) -> EventMasks:
    """frame: canonical replay frame of the window, tokens = tok.encode(frame), book = the book
    just before the first event. events (raw, optional) lets the book resync after a
    resubscribe snapshot inside the window."""
    lay = tok.layout
    tpe = tok.tokens_per_event
    rows = tokens.reshape(-1, tpe)
    assert len(rows) == frame.height
    p1, p2 = lay.level_pos
    r1, r2 = lay.ranges()[p1], lay.ranges()[p2]
    sim = Simulator(tok, copy.deepcopy(book), int(frame["ts_ns"][0]), mask=mask)
    cons = LevelConstraint(sim, mask)
    live = sim.book
    row = np.full(len(rows), -1, dtype=np.int64)
    dt_rule = np.zeros(len(rows), dtype=np.int8)
    first: list[np.ndarray] = []
    second: list[np.ndarray] = []
    v = {"kind": 0, "first": 0, "second": 0, "dt": 0, "ref_mismatch": 0}
    resyncs = 0
    cols = frame.select("ts_ns", "side", "price", "size", "mid2", "spread").to_numpy()
    for i, (toks, (ts, side, price, size, mid2, spread)) in enumerate(zip(rows, cols,
                                                                         strict=True)):
        new_msg = int(toks[-1]) != lay.dt0
        ref_now = (int(mid2 - spread) // 2, int(mid2 + spread) // 2)
        if new_msg and (live.best_bid(), live.best_ask()) != ref_now and events is not None:
            live = sim.book = _book_before(events, int(ts))  # resubscribed: rebuild
            resyncs += 1
        prefix = tuple(int(t) for t in toks[:p1])
        for k in range(p1):
            if int(toks[k]) in cons.prefix_forbidden(prefix[:k]):
                v["kind"] += 1
        a1 = cons.begin(prefix)
        if a1 is not None:
            a2 = cons.second(int(toks[p1]))
            v["first"] += int(int(toks[p1]) not in set(a1.tolist()))
            v["second"] += int(a2 is None or int(toks[p2]) not in set(a2.tolist()))
            rule = cons.dt_rule(int(toks[p2]))
            dt_rule[i] = {None: DT_ANY, "same": DT_SAME, "new": DT_NEW}[rule]
            if (rule == "same" and new_msg) or (rule == "new" and not new_msg):
                v["dt"] += 1
            row[i] = len(first)
            first.append(_pack(a1, *r1))
            second.append(_pack(a2 if a2 is not None else np.empty(0, np.int64), *r2))
        if new_msg:
            sim.ref = (live.best_bid(), live.best_ask())
            if sim.ref != ref_now:
                v["ref_mismatch"] += 1
        live.apply(int(side), int(price), int(size))
    w1, w2 = (r1[1] - r1[0] + 7) // 8, (r2[1] - r2[0] + 7) // 8
    return EventMasks(r1, r2, row,
                      np.stack(first) if first else np.zeros((0, w1), np.uint8),
                      np.stack(second) if second else np.zeros((0, w2), np.uint8),
                      dt_rule, v, resyncs)


def _book_before(events: pl.DataFrame, ts_ns: int) -> Book:
    from counterflow.book import book_at

    return book_at(events, ts_ns)


def allowed_matrix(em: EventMasks, event: torch.Tensor, fld: torch.Tensor, lay: Layout,
                   vocab: int) -> torch.Tensor:
    """(N, vocab) bool: tokens allowed as the target at each position, given the event index
    and field of each target. Unconstrained positions allow everything (the plain loss); a
    constrained level or dt position allows exactly what generation would."""
    p1, p2 = lay.level_pos
    dt_pos = lay.tokens_per_event - 1
    n = len(event)
    allowed = torch.ones(n, vocab, dtype=torch.bool)
    row = torch.from_numpy(em.row)[event]
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8)
    for pos, bits, (lo, hi) in ((p1, em.first, em.first_range),
                                (p2, em.second, em.second_range)):
        sel = torch.nonzero((fld == pos) & (row >= 0))[:, 0]
        if len(sel) == 0:
            continue
        packed = torch.from_numpy(bits)[row[sel]]  # (k, nbytes)
        unpacked = ((packed[:, :, None] >> shifts) & 1).flatten(1)[:, : hi - lo].bool()
        allowed[sel] = False
        allowed[sel, lo:hi] = unpacked
    rule = torch.from_numpy(em.dt_rule)[event]
    for r, (lo, hi) in ((DT_SAME, (lay.dt0, lay.dt0 + 1)), (DT_NEW, (lay.dt0 + 1, vocab))):
        sel = torch.nonzero((fld == dt_pos) & (rule == r))[:, 0]
        if len(sel):
            allowed[sel] = False
            allowed[sel, lo:hi] = True
    return allowed
