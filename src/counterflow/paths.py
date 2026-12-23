"""Book paths of decoded streams on a fixed time grid: what /simulate and the impact
harness report. Streams go through counterflow.book.replay, the same code the metrics use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from counterflow.book import replay


@dataclass
class BookPath:
    ts_ns: np.ndarray  # (T,) grid times
    mid2: np.ndarray  # (T,) int64: best bid + best ask (twice the mid, exact); -1 before any state
    spread: np.ndarray  # (T,) int64: best ask - best bid, fixed-point; -1 before any state


def grid(start: int, end: int, step_ns: int) -> np.ndarray:
    return np.arange(start, end + 1, step_ns, dtype=np.int64)


def book_path(events: pl.DataFrame, ts_grid: np.ndarray) -> BookPath:
    """The last two-sided message-end book at or before each grid time."""
    st = replay(events).states.sort("ts_ns")
    g = pl.DataFrame({"ts_ns": ts_grid})
    j = g.join_asof(st, on="ts_ns", strategy="backward")
    bb = j["best_bid"].fill_null(-1).to_numpy()
    ba = j["best_ask"].fill_null(-1).to_numpy()
    ok = (bb >= 0) & (ba >= 0)
    return BookPath(ts_grid, np.where(ok, bb + ba, -1), np.where(ok, ba - bb, -1))


@dataclass
class PairedImpact:
    """Signed mid change caused by the order: sign * (mid_with - mid_without), per pair.
    Positive means the price moved in the order's direction."""

    ticks: np.ndarray  # (pairs, T) float
    bp: np.ndarray  # (pairs, T) float, relative to the no-order mid


def paired_impact(base: list[BookPath], order: list[BookPath], sign: int,
                  tick: int) -> PairedImpact:
    b = np.stack([p.mid2 for p in base]).astype(np.float64)
    o = np.stack([p.mid2 for p in order]).astype(np.float64)
    bad = (b < 0) | (o < 0)
    d = sign * (o - b) / 2  # fixed-point price units
    ticks = np.where(bad, np.nan, d / tick)
    bp = np.where(bad, np.nan, d / np.where(b > 0, b / 2, np.nan) * 1e4)
    return PairedImpact(ticks, bp)


def mean_se(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, standard error and count over axis 0, ignoring NaN."""
    n = np.sum(~np.isnan(x), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.nansum(x, axis=0) / np.maximum(n, 1), np.nan)
        dev = np.where(np.isnan(x), 0.0, x - mean)
        var = np.sum(dev**2, axis=0) / np.maximum(n - 1, 1)
        se = np.where(n > 1, np.sqrt(var / np.maximum(n, 1)), np.nan)
    return mean, se, n
