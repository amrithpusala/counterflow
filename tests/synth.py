"""Synthetic order book streams for tests (no real data needed, so CI runs anywhere)."""

from __future__ import annotations

import numpy as np
import polars as pl

TICK = 1_000_000  # $0.01 at the 1e-8 fixed-point scale
LOT = 21_968


def make_events(rows: list[tuple[int, int, int, int, int]]) -> pl.DataFrame:
    """rows: (side, flags, price, size, exchange_ts_ns)."""
    cols = list(zip(*rows, strict=True))
    names = ("side", "flags", "price", "size", "exchange_ts_ns")
    return pl.DataFrame({n: list(c) for n, c in zip(names, cols, strict=True)},
                        schema={n: pl.Int64 for n in names})


def random_stream(n_msgs: int = 400, seed: int = 0, sparse: bool = True) -> pl.DataFrame:
    """A snapshot then n_msgs messages of random adds/updates/deletes around a drifting mid.
    Each message has one timestamp. The book is never left crossed at a message end."""
    rng = np.random.default_rng(seed)
    mid = 4_600_000 * TICK
    gap = 40 if sparse else 1
    bids = {mid - TICK - gap * TICK * i: LOT * int(rng.integers(1, 50)) for i in range(60)}
    asks = {mid + gap * TICK * i: LOT * int(rng.integers(1, 50)) for i in range(60)}
    rows: list[tuple[int, int, int, int, int]] = []
    ts = 1_797_817_846_000_000_000
    first = True
    for book, side in ((bids, 0), (asks, 1)):
        for p, s in book.items():
            rows.append((side, 1 | (4 if first else 0), p, s, ts))
            first = False
    for _ in range(n_msgs):
        ts += int(rng.integers(20, 120)) * 1_000_000
        for _ in range(int(rng.integers(1, 12))):
            side = int(rng.integers(2))
            book = bids if side == 0 else asks
            bb, ba = max(bids), min(asks)
            r = rng.random()
            if r < 0.45 or len(book) < 5:  # add, never crossing
                depth = int(rng.geometric(0.02))
                p = (ba - TICK * depth) if side == 0 else (bb + TICK * depth)
                if (side == 0 and p >= ba) or (side == 1 and p <= bb):
                    continue
                s = book.get(p, 0) + LOT * int(rng.integers(1, 30))
            elif r < 0.6:
                p = list(book)[int(rng.integers(len(book)))]
                s = max(book[p] + LOT * int(rng.integers(-5, 6)), LOT)
            else:
                keys = sorted(book, reverse=(side == 0))
                p = keys[min(int(rng.geometric(0.3)) - 1, len(keys) - 1)]
                s = 0
            if s == 0:
                book.pop(p, None)
            else:
                book[p] = s
            rows.append((side, 0, p, s, ts))
    return make_events(rows)
