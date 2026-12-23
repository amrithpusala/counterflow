"""Load one feed from TickVault segments, replay it, and split it by exchange time."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from counterflow.book import Book, Replay, book_at, replay
from counterflow.io.segment import read_events


def feed_segments(data_dir: str | Path, exchange: str, symbol: str) -> list[Path]:
    """Hourly event segments of one feed in time order (symbol in file-safe form: BTC-USD)."""
    root = Path(data_dir) / "events" / exchange / symbol
    segs = sorted(root.glob("*/*.seg"))
    if not segs:
        raise FileNotFoundError(f"no event segments under {root}")
    return segs


def load_events(data_dir: str | Path, exchange: str, symbol: str) -> pl.DataFrame:
    return pl.concat([read_events(p) for p in feed_segments(data_dir, exchange, symbol)])


@dataclass
class Split:
    """Time-based split. Boundaries are exchange times in ns."""

    events: pl.DataFrame  # raw events (for rebuilding the book at a boundary)
    replay: Replay
    t0: int  # first replayed event
    boundaries: dict[str, tuple[int, int]]  # name -> [start, end)

    def frame(self, name: str) -> pl.DataFrame:
        lo, hi = self.boundaries[name]
        return self.replay.frame.filter((pl.col("ts_ns") >= lo) & (pl.col("ts_ns") < hi))

    def states(self, name: str) -> pl.DataFrame:
        lo, hi = self.boundaries[name]
        return self.replay.states.filter((pl.col("ts_ns") >= lo) & (pl.col("ts_ns") < hi))

    def book_at(self, ts_ns: int) -> Book:
        return book_at(self.events, ts_ns)


def split_by_minutes(events: pl.DataFrame,
                     parts: Mapping[str, tuple[float, float]]) -> Split:
    """parts: name -> (start_min, end_min) measured from the first replayed event."""
    r = replay(events)
    t0 = int(r.frame["ts_ns"][0])
    b = {k: (t0 + int(lo * 60e9), t0 + int(hi * 60e9)) for k, (lo, hi) in parts.items()}
    return Split(events, r, t0, b)
