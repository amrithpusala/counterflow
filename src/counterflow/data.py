"""Load one feed from TickVault segments, replay it, and split it by exchange time.

Several data directories (e.g. a local recording and the Azure data synced to
~/tickvault-data/) are merged into one stream:

- events are stably sorted by exchange time; each recording starts with a snapshot, and
  replay resets the book at every snapshot
- the same exchange update seen by two recordings is kept once, from the recording that
  started first (which also comes first at equal exchange times). Two events are the same if
  they agree on every field but recv_ts_ns and are the n-th such event in their own
  directory (so repeats inside one recording are never merged)
- a gap of more than `max_gap_s` between events with no snapshot after it leaves the book
  stale, so events after it are dropped until the next snapshot. `split_by_minutes`
  refuses an evaluation part ("test", "floor") that overlaps a gap; training parts may span
  one, since the book restarts from the snapshot after it
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from counterflow.book import Book, Replay, book_at, replay
from counterflow.io.segment import FLAG_SNAPSHOT, read_events

MAX_GAP_S = 60.0
DataDirs = str | Path | Sequence[str | Path]
_SAME = ["exchange", "symbol", "side", "flags", "exchange_ts_ns", "price", "size", "seq_tag",
         "seq_a", "seq_b"]


def feed_segments(data_dir: str | Path, exchange: str, symbol: str) -> list[Path]:
    """Hourly event segments of one feed in time order (symbol in file-safe form: BTC-USD),
    plain `.seg` or compressed `.seg.zst`."""
    root = Path(data_dir) / "events" / exchange / symbol
    segs = sorted([*root.glob("*/*.seg"), *root.glob("*/*.seg.zst")])
    if not segs:
        raise FileNotFoundError(f"no event segments under {root}")
    both = [str(p.relative_to(root)) for p in segs
            if p.suffix == ".zst" and p.with_suffix("").exists()]
    if both:  # TickVault retention leaves both only when it failed: let a human decide
        raise ValueError(f"{root}: both .seg and .seg.zst for {both}")
    return segs


def _as_dirs(data: DataDirs) -> list[Path]:
    return [Path(data)] if isinstance(data, str | Path) else [Path(d) for d in data]


def load_events(data: DataDirs, exchange: str, symbol: str,
                max_gap_s: float = MAX_GAP_S) -> pl.DataFrame:
    """One feed's events from one or more data directories, merged in exchange time."""
    dirs = _as_dirs(data)
    frames = []
    for i, d in enumerate(dirs):
        f = pl.concat([read_events(p) for p in feed_segments(d, exchange, symbol)])
        frames.append(f.with_columns(pl.lit(i, dtype=pl.UInt16).alias("_src")))
    # rank recordings by their first event, so the order of `data` doesn't matter: at equal
    # exchange times and for duplicates, the earlier-starting recording comes first
    frames.sort(key=lambda f: (f["exchange_ts_ns"][0], f["_src"][0]))
    frames = [f.with_columns(pl.lit(r, dtype=pl.UInt16).alias("_src"))
              for r, f in enumerate(frames)]
    ev = pl.concat(frames)
    if len(dirs) > 1:
        ev = (ev.with_columns(pl.int_range(pl.len()).over(["_src", *_SAME]).alias("_occ"))
              .sort("exchange_ts_ns", "_src", maintain_order=True)
              .unique(subset=[*_SAME, "_occ"], keep="first", maintain_order=True)
              .drop("_occ"))
    return drop_stale(ev.drop("_src"), max_gap_s)


def drop_stale(events: pl.DataFrame, max_gap_s: float = MAX_GAP_S) -> pl.DataFrame:
    """Drop the events after each gap longer than max_gap_s until the next snapshot."""
    ts = events["exchange_ts_ns"].to_numpy()
    snap = (events["flags"].to_numpy() & FLAG_SNAPSHOT) > 0
    gap = np.zeros(len(ts), dtype=bool)
    gap[1:] = np.diff(ts) > max_gap_s * 1e9
    if not gap.any():
        return events
    # stale from a gap up to (not including) the next snapshot event
    last_gap = np.maximum.accumulate(np.where(gap, np.arange(len(ts)), -1))
    last_snap = np.maximum.accumulate(np.where(snap, np.arange(len(ts)), -1))
    stale = (last_gap >= 0) & (last_snap < last_gap)
    return events.filter(pl.Series(~stale))


def find_gaps(events: pl.DataFrame, max_gap_s: float = MAX_GAP_S) -> list[tuple[int, int]]:
    """(last event before, first event after) of every gap longer than max_gap_s, in ns."""
    ts = events["exchange_ts_ns"].to_numpy()
    idx = np.flatnonzero(np.diff(ts) > max_gap_s * 1e9)
    return [(int(ts[i]), int(ts[i + 1])) for i in idx]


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


def split_by_minutes(events: pl.DataFrame, parts: Mapping[str, tuple[float, float]],
                     contiguous: Sequence[str] = ("test", "floor")) -> Split:
    """parts: name -> (start_min, end_min) measured from the first replayed event.

    Raises if a part named in `contiguous` overlaps a gap in the data (see `find_gaps`).
    """
    r = replay(events)
    t0 = int(r.frame["ts_ns"][0])
    b = {k: (t0 + int(lo * 60e9), t0 + int(hi * 60e9)) for k, (lo, hi) in parts.items()}
    for g0, g1 in find_gaps(events):
        for k, (lo, hi) in b.items():
            if k in contiguous and lo < g1 and g0 < hi:
                raise ValueError(f"part {k!r} [{(lo - t0) / 60e9:.2f}, {(hi - t0) / 60e9:.2f}) "
                                 f"min spans a {(g1 - g0) / 1e9:.0f} s gap in the data at "
                                 f"{(g0 - t0) / 60e9:.2f} min")
    return Split(events, r, t0, b)
