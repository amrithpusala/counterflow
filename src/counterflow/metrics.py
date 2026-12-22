"""Stylized-fact metrics for comparing event streams (real vs generated).

Every stream is first replayed through counterflow.book.replay, so real, model and Hawkes
streams are measured by the same code. Each metric produces a sample; two samples are
compared with the Wasserstein-1 distance (in the metric's own units, and divided by the
reference sample's std so metrics can be read side by side) and the two-sample KS statistic.

1. spread          : best ask - best bid in ticks, sampled on a 100 ms grid (time-weighted,
                     so bursts of messages do not dominate)
2. returns         : 1 s log mid returns, in basis points
3. inter-arrival   : seconds between consecutive messages (timestamp groups)
4. order size      : |size change| of ADD and INC events, in base units (BTC)
5. vol clustering  : the sample is rolling 30 s realized vol of 1 s returns (bp); in addition
                     `acf_abs_returns` gives the autocorrelation of |r| at lags 1..30 and
                     `acf_gap` the mean absolute difference between two ACF curves
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import ks_2samp, wasserstein_distance

from counterflow.book import EventType, Replay
from counterflow.io.segment import SCALE

METRICS = ("spread", "returns", "inter_arrival", "order_size", "vol_clustering")
ACF_LAGS = 30


def _grid_states(states: pl.DataFrame, start: int, end: int, step_ns: int) -> pl.DataFrame:
    """Last book state at or before each grid time in [start, end)."""
    grid = pl.DataFrame({"ts_ns": np.arange(start, end, step_ns, dtype=np.int64)})
    return grid.join_asof(states.sort("ts_ns"), on="ts_ns", strategy="backward").drop_nulls()


def samples(r: Replay, start: int, end: int, tick: int) -> dict[str, np.ndarray]:
    """Metric samples for the window [start, end) of a replayed stream."""
    st = r.states.filter((pl.col("ts_ns") >= start) & (pl.col("ts_ns") < end))
    fr = r.frame.filter((pl.col("ts_ns") >= start) & (pl.col("ts_ns") < end))
    # the state just before the window anchors the grids
    states = r.states.filter(pl.col("ts_ns") < end)
    g100 = _grid_states(states, start, end, 100_000_000)
    spread = ((g100["best_ask"] - g100["best_bid"]).to_numpy() / tick).astype(np.float64)
    g1 = _grid_states(states, start, end, 1_000_000_000)
    mid = (g1["best_ask"] + g1["best_bid"]).to_numpy() / 2
    rets = np.diff(np.log(mid)) * 1e4
    ts = st["ts_ns"].to_numpy()
    ia = np.diff(ts) / 1e9
    t = fr["type"].to_numpy()
    sz = np.abs(fr["delta"].to_numpy())[(t == EventType.ADD) | (t == EventType.INC)] / SCALE
    w = 30
    rv = np.array([rets[i : i + w].std() for i in range(len(rets) - w + 1)]) if len(
        rets) >= w else np.array([])
    return {"spread": spread, "returns": rets, "inter_arrival": ia, "order_size": sz,
            "vol_clustering": rv}


def acf_abs_returns(rets: np.ndarray, lags: int = ACF_LAGS) -> np.ndarray:
    x = np.abs(rets) - np.abs(rets).mean()
    denom = float(np.dot(x, x))
    if denom == 0 or len(x) <= lags:
        return np.full(lags, np.nan)
    return np.array([np.dot(x[:-k], x[k:]) / denom for k in range(1, lags + 1)])


def acf_gap(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.nanmean(np.abs(a - b)))


@dataclass
class Distance:
    w1: float  # Wasserstein-1, metric units
    w1_norm: float  # W1 / std of the reference sample
    ks: float  # KS statistic, 0..1
    n_ref: int
    n_other: int


def distance(ref: np.ndarray, other: np.ndarray) -> Distance:
    if len(ref) == 0 or len(other) == 0:
        return Distance(float("nan"), float("nan"), float("nan"), len(ref), len(other))
    w1 = float(wasserstein_distance(ref, other))
    sd = float(np.std(ref))
    return Distance(w1, w1 / sd if sd > 0 else float("nan"),
                    float(ks_2samp(ref, other).statistic), len(ref), len(other))


def summary(s: dict[str, np.ndarray]) -> dict[str, float]:
    """A few human-readable numbers per metric, for the report."""
    out: dict[str, float] = {}
    for k, v in s.items():
        if len(v):
            out[f"{k}/median"] = float(np.median(v))
            out[f"{k}/p99"] = float(np.quantile(v, 0.99))
            out[f"{k}/std"] = float(np.std(v))
    return out
