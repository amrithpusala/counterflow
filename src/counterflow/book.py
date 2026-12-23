"""L2 order book replay over TickVault BookEvents.

TickVault events carry the *absolute* size now resting at a level, so the kind of change is
derived by diffing against the book: ADD (level appears), INC, DEC, DEL (level removed).
All prices and sizes are int64 fixed-point at 1e-8.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import polars as pl
from sortedcontainers import SortedDict

from counterflow.io.segment import FLAG_BATCH_START, FLAG_SNAPSHOT

BID, ASK = 0, 1


class EventType(IntEnum):
    ADD = 0
    INC = 1
    DEC = 2
    DEL = 3
    NOOP = 4  # size unchanged, or delete of an absent level (kept for counting, never tokenized)


class Book:
    def __init__(self) -> None:
        self.sides: tuple[SortedDict, SortedDict] = (SortedDict(), SortedDict())
        # numpy mirror of each side (prices ascending, sizes), built on first use by arrays()
        # and then kept in step by apply(); None when not built
        self._arr: list[tuple[np.ndarray, np.ndarray] | None] = [None, None]

    def clear(self) -> None:
        self.sides[BID].clear()
        self.sides[ASK].clear()
        self._arr = [None, None]

    def arrays(self, side: int) -> tuple[np.ndarray, np.ndarray]:
        """(prices ascending, sizes) of one side as int64 arrays. Read-only: the book updates
        them in place as events apply, so the first call is O(levels) and later ones O(1)."""
        a = self._arr[side]
        if a is None:
            lv = self.sides[side]
            a = (np.fromiter(lv.keys(), dtype=np.int64, count=len(lv)),
                 np.fromiter(lv.values(), dtype=np.int64, count=len(lv)))
            self._arr[side] = a
        return a

    def best_bid(self) -> int | None:
        b = self.sides[BID]
        return b.peekitem(-1)[0] if b else None

    def best_ask(self) -> int | None:
        a = self.sides[ASK]
        return a.peekitem(0)[0] if a else None

    def mid2(self) -> int | None:
        """Twice the mid price (exact integer), or None if a side is empty."""
        bb, ba = self.best_bid(), self.best_ask()
        return None if bb is None or ba is None else bb + ba

    def spread(self) -> int | None:
        bb, ba = self.best_bid(), self.best_ask()
        return None if bb is None or ba is None else ba - bb

    def size_at(self, side: int, price: int) -> int:
        return int(self.sides[side].get(price, 0))

    def nearest(self, side: int, price: int) -> int | None:
        """The existing level on `side` closest to `price` (ties go to the better price)."""
        levels = self.sides[side]
        if not levels:
            return None
        i = levels.bisect_left(price)
        cands = [int(levels.keys()[j]) for j in (i - 1, i) if 0 <= j < len(levels)]
        better = max if side == BID else min
        best_d = min(abs(c - price) for c in cands)
        return better(c for c in cands if abs(c - price) == best_d)

    def apply(self, side: int, price: int, size: int) -> tuple[EventType, int]:
        """Set the level to `size`. Returns (event type, signed size delta)."""
        levels = self.sides[side]
        prev = int(levels.get(price, 0))
        if size == 0:
            if prev == 0:
                return EventType.NOOP, 0
            del levels[price]
            self._mirror(side, price, 0, prev)
            return EventType.DEL, -prev
        levels[price] = size
        self._mirror(side, price, size, prev)
        if prev == 0:
            return EventType.ADD, size
        if size > prev:
            return EventType.INC, size - prev
        if size < prev:
            return EventType.DEC, size - prev
        return EventType.NOOP, 0

    def _mirror(self, side: int, price: int, size: int, prev: int) -> None:
        a = self._arr[side]
        if a is None:
            return
        keys, sizes = a
        i = int(np.searchsorted(keys, price))
        if size == 0:
            self._arr[side] = (np.delete(keys, i), np.delete(sizes, i))
        elif prev == 0:
            self._arr[side] = (np.insert(keys, i, price), np.insert(sizes, i, size))
        else:
            sizes[i] = size

    def uncross(self, side: int, price: int) -> list[int]:
        """Remove opposite-side levels at or through `price`, as a marketable order would.
        Returns the removed prices. Real data never needs this; generated streams do."""
        opp = self.sides[1 - side]
        self._arr[1 - side] = None  # rare (generated streams only): rebuilt on next use
        removed: list[int] = []
        if side == BID:
            while opp and opp.peekitem(0)[0] <= price:
                removed.append(int(opp.popitem(0)[0]))
        else:
            while opp and opp.peekitem(-1)[0] >= price:
                removed.append(int(opp.popitem(-1)[0]))
        return removed


@dataclass
class Replay:
    """Result of replaying a stream.

    frame: one row per tokenizable event (snapshot and no-op events excluded), with the
        reference book state the event is measured against: the book at the end of the
        previous timestamp group. Coinbase stamps a whole message with one exchange time,
        and books cross transiently inside a message, so per-event states are not usable.
    states: one row per timestamp group: the book after the group (ts, best bid/ask).
    """

    frame: pl.DataFrame
    states: pl.DataFrame
    noop_count: int = 0
    snapshot_count: int = 0
    crossed_states: int = 0  # timestamp groups that ended with bid >= ask
    one_sided_skipped: int = 0  # events while a side was empty
    canonical_violations: int = 0  # groups touching one price twice (left in feed order)


_EVENT_COLS = ("ts_ns", "side", "price", "size", "type", "delta", "mid2", "spread")


# order of event types inside a message in the canonical frame: removals first
_CANONICAL_RANK = {EventType.DEL: 0, EventType.DEC: 1, EventType.INC: 2, EventType.ADD: 3}


def replay(events: pl.DataFrame, canonical: bool = True) -> Replay:
    """Replay events (columns side, flags, price, size, exchange_ts_ns) in order.

    Snapshot events reset the book and are not emitted. Events before the first snapshot are
    skipped. Crossed group-end states are counted, never repaired.

    canonical: reorder the frame inside each timestamp group as DEL, DEC, INC, ADD (stable).
    A Coinbase message never touches a price twice, so this is lossless: the book at every
    message end is unchanged. In this order no ADD crosses the live book, which is what lets
    the book-constrained decoder reject crossing ADDs without rejecting any real event.
    `canonical_violations` counts groups that touch a price twice (then order is kept).
    """
    book = Book()
    seen_snapshot = in_snapshot = False
    out: dict[str, list[int]] = {k: [] for k in _EVENT_COLS}
    st: dict[str, list[int]] = {"ts_ns": [], "best_bid": [], "best_ask": []}
    r = Replay(frame=pl.DataFrame(), states=pl.DataFrame())
    ref: tuple[int, int] | None = None
    group_ts: int | None = None
    snap_ts = 0

    def close_group() -> None:
        nonlocal ref
        bb, ba = book.best_bid(), book.best_ask()
        if group_ts is None or bb is None or ba is None:
            ref = None
            return
        st["ts_ns"].append(group_ts)
        st["best_bid"].append(bb)
        st["best_ask"].append(ba)
        if bb >= ba:
            r.crossed_states += 1
        ref = (bb, ba)

    cols = events.select("side", "flags", "price", "size", "exchange_ts_ns").to_numpy()
    for side_, flags_, price_, size_, ts_ in cols:
        side, flags, price, size, ts = int(side_), int(flags_), int(price_), int(size_), int(ts_)
        if flags & FLAG_SNAPSHOT:
            if flags & FLAG_BATCH_START or not in_snapshot:
                book.clear()
                in_snapshot = True
            book.apply(side, price, size)
            seen_snapshot = True
            snap_ts = ts
            r.snapshot_count += 1
            continue
        if in_snapshot:
            in_snapshot = False
            group_ts = snap_ts
            close_group()  # reference = the snapshot book, stamped with the snapshot's time
            group_ts = ts
        if not seen_snapshot:
            continue
        if ts != group_ts:
            close_group()
            group_ts = ts
        etype, delta = book.apply(side, price, size)
        if etype == EventType.NOOP:
            r.noop_count += 1
            continue
        if ref is None:
            r.one_sided_skipped += 1
            continue
        bb, ba = ref
        for k, v in zip(_EVENT_COLS, (ts, side, price, size, int(etype), delta, bb + ba, ba - bb),
                        strict=True):
            out[k].append(v)
    close_group()
    r.frame = pl.DataFrame({k: np.asarray(v, dtype=np.int64) for k, v in out.items()})
    if canonical and r.frame.height:
        r.frame, r.canonical_violations = _canonical(r.frame)
    r.states = pl.DataFrame({k: np.asarray(v, dtype=np.int64) for k, v in st.items()})
    return r


def _canonical(frame: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    ts = frame["ts_ns"].to_numpy()
    group = np.concatenate([[0], np.cumsum(ts[1:] != ts[:-1])])
    rank = np.zeros(len(ts), dtype=np.int64)
    t = frame["type"].to_numpy()
    for et, k in _CANONICAL_RANK.items():
        rank[t == int(et)] = k
    g = pl.DataFrame({"g": group, "side": frame["side"], "price": frame["price"]})
    dup = g.group_by("g", "side", "price").len().filter(pl.col("len") > 1)["g"].unique()
    bad = np.isin(group, dup.to_numpy())
    rank[bad] = 0  # keep feed order inside groups that touch a price twice
    order = np.lexsort((np.arange(len(ts)), rank, group))
    return frame[order], len(dup)


def book_at(events: pl.DataFrame, ts_ns: int) -> Book:
    """The book after every event with exchange_ts_ns < ts_ns (snapshots reset it)."""
    book = Book()
    in_snapshot = False
    cols = events.filter(pl.col("exchange_ts_ns") < ts_ns).select(
        "side", "flags", "price", "size").to_numpy()
    for side, flags, price, size in cols:
        if flags & FLAG_SNAPSHOT:
            if flags & FLAG_BATCH_START or not in_snapshot:
                book.clear()
                in_snapshot = True
        else:
            in_snapshot = False
        book.apply(int(side), int(price), int(size))
    return book
