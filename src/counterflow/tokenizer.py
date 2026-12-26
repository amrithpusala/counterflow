"""Event tokenizers. Full vocabularies and the measurements behind them: docs/tokenizer.md.

Two layouts share size/dt binning, far-level reservoirs and the book-aware decoder:

- `MidBlock` (Phase 1, 6 tokens): [type] [side] [level_hi] [level_lo] [size] [dt]
  level = signed ticks from the reference mid, lossless to +/-65,535 as a 256-tick block plus
  a fine offset inside it.
- `Touch` (Phase 2, 5 tokens): [kind] [level] [level_fine] [size] [dt]
  kind = type x side in one token. level = signed ticks from the *same-side best* of the
  reference book (0 = at the touch, < 0 = inside the spread, > 0 = deeper). Offsets in
  [-64, 447] are one exact `level` token, and `level_fine` is then the NULL token. Beyond
  that, `level` is a coarse 256-tick block (or a far bin) and `level_fine` the offset inside it.

Both are lossless to 65,535 ticks; Phase 1 showed that binned prices make the decoded book
drift (docs/tokenizer.md). The reference book is the book at the end of the previous
timestamp group, see counterflow.book.replay.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from counterflow.book import ASK, BID, Book, EventType

N_TYPES = 4
N_SIDES = 2
LO = 256  # fine radix
N_COARSE = 256  # coarse blocks per sign: |offset| < 65536 is lossless
EXACT_MAX = LO * N_COARSE
FAR_BINS = 12
FAR_MAX = 2**23  # ticks; the last far bin is open-ended
FAR_EDGES = np.unique(np.round(np.geomspace(EXACT_MAX, FAR_MAX, FAR_BINS)).astype(np.int64))
N_FAR = len(FAR_EDGES)
N_SIZE_BINS = 32
N_DT_BINS = 32  # includes the dt == 0 token
N_SPREAD = 12  # spread-feature buckets: 1 tick, 2, 3-4, 5-8, ..., > 1024 ticks


def spread_bucket(ticks: np.ndarray) -> np.ndarray:
    """Bucket of a reference spread in ticks: 0 for <= 1, then ceil(log2), capped."""
    t = np.maximum(np.asarray(ticks, dtype=np.int64), 1)
    return np.minimum(np.ceil(np.log2(t)).astype(np.int64), N_SPREAD - 1)


N_ACTIVITY = 32  # activity-feature buckets: round(4 log2(mean events per message)), capped
ACTIVITY_MSGS = 500  # the trailing mean covers this many completed messages (~25 s)


def activity_bucket(mean: np.ndarray | float) -> np.ndarray:
    """Bucket of a trailing mean message size: round(4 log2(mean)), in [0, N_ACTIVITY)."""
    m = np.maximum(np.asarray(mean, dtype=np.float64), 1.0)
    return np.minimum(np.round(4 * np.log2(m)).astype(np.int64), N_ACTIVITY - 1)


def message_ids(ts: np.ndarray) -> np.ndarray:
    """Message index of each event: a new message starts wherever the timestamp changes
    (the dt token is not dt0), exactly as the dt field encodes it."""
    return np.concatenate([[0], np.cumsum(np.diff(ts) != 0)]).astype(np.int64)


def activity_per_event(ts: np.ndarray) -> np.ndarray:
    """Activity bucket of each event: the mean size of the ACTIVITY_MSGS messages completed
    before the event's own message (bucket 0 before the first one completes)."""
    msg = message_ids(ts)
    sizes = np.bincount(msg).astype(np.float64)
    c = np.concatenate([[0.0], np.cumsum(sizes)])
    j = np.arange(len(sizes))
    lo = np.maximum(j - ACTIVITY_MSGS, 0)
    mean = (c[j] - c[lo]) / np.maximum(j - lo, 1)
    return activity_bucket(mean)[msg]


class Activity:
    """The activity feature online, one event at a time, for generation. Seeded with the
    real history before the prompt ends; `push` gives the bucket of each new event."""

    def __init__(self, ts: np.ndarray) -> None:
        sizes = np.bincount(message_ids(ts)) if len(ts) else np.zeros(1, np.int64)
        self.done = [int(v) for v in sizes[:-1][-ACTIVITY_MSGS:]]
        self.total = sum(self.done)
        self.cur = int(sizes[-1])

    def push(self, new_message: bool) -> int:
        if new_message:
            self.done.append(self.cur)
            self.total += self.cur
            if len(self.done) > ACTIVITY_MSGS:
                self.total -= self.done.pop(0)
            self.cur = 0
        self.cur += 1
        return int(activity_bucket(self.total / max(len(self.done), 1)))
RESERVOIR = 512

PAD, BOS = 0, 1
N_SPECIAL = 2

SampleFar = Callable[[int, int], int]  # (far bin index, sign) -> magnitude in ticks


def tick_offset(price: np.ndarray, mid2: np.ndarray, tick: int) -> np.ndarray:
    """Signed tick distance from mid: ceil(|2p - mid2| / (2 tick)) * sign(2p - mid2)."""
    d = 2 * price - mid2
    return np.sign(d) * ((np.abs(d) + 2 * tick - 1) // (2 * tick))


def price_from_tick_offset(m: int, mid2: int, tick: int) -> int:
    """Inverse of tick_offset for on-grid prices (exact round trip)."""
    if mid2 % (2 * tick) == 0:  # mid on the grid
        return mid2 // 2 + m * tick
    lo = (mid2 // 2 // tick) * tick  # mid is half a tick off the grid; lo is just below it
    return lo + m * tick if m > 0 else lo + (m + 1) * tick


def touch_offset(price: np.ndarray, side: np.ndarray, best_bid: np.ndarray,
                 best_ask: np.ndarray, tick: int) -> np.ndarray:
    """Signed ticks from the same-side best: bids (bb - p), asks (p - ba)."""
    return np.where(side == BID, best_bid - price, price - best_ask) // tick


def price_from_touch_offset(d: int, side: int, best_bid: int, best_ask: int, tick: int) -> int:
    return best_bid - d * tick if side == BID else best_ask + d * tick


def _far_bin(mag: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(FAR_EDGES, mag, side="right") - 1, 0, N_FAR - 1)


def _ref_book(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mid2, spread = frame["mid2"].to_numpy(), frame["spread"].to_numpy()
    return (mid2 - spread) // 2, (mid2 + spread) // 2


class Layout:
    """Token layout of one event. The last two positions are always [size] [dt]."""

    name: str
    fields: tuple[str, ...]
    vocab_size: int
    size0: int
    dt0: int

    # external position j holds internal token perm[j]; internally an event is always
    # [*head, size, dt]. Identity unless a layout reorders its tokens.
    perm: tuple[int, ...] | None = None

    @property
    def tokens_per_event(self) -> int:
        return len(self.fields)

    @property
    def order(self) -> np.ndarray:
        return np.asarray(self.perm if self.perm else range(self.tokens_per_event))

    @functools.cached_property
    def inverse(self) -> np.ndarray:
        """internal position -> external position."""
        return np.argsort(self.order)

    @property
    def dt_pos(self) -> int:
        return int(self.inverse[self.tokens_per_event - 1])

    @property
    def size_pos(self) -> int:
        return int(self.inverse[self.tokens_per_event - 2])

    def ranges(self) -> list[tuple[int, int]]:
        """Token range [lo, hi) allowed at each position, unconditionally."""
        raise NotImplementedError

    def conditional(self) -> dict[int, tuple[Callable[[int], int], list[tuple[int, int]]]]:
        """Positions whose valid range depends on the previous token:
        position -> (class of the previous token, allowed range per class)."""
        return {}

    level_pos: tuple[int, int]  # positions of the two level tokens

    def far_magnitudes(self, frame: pl.DataFrame, tick: int) -> np.ndarray:
        """|offset| of every event whose level falls in a far bin (for the reservoirs)."""
        raise NotImplementedError

    def prefix_kind(self, prefix: tuple[int, ...]) -> tuple[int, int]:
        """(event type, side) from the tokens before the level tokens."""
        raise NotImplementedError

    def price_offsets(self, price: np.ndarray, side: int, bb: int, ba: int,
                      tick: int) -> np.ndarray:
        """Signed level offsets of prices on `side` against reference best bid/ask."""
        raise NotImplementedError

    def level_pair(self, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Offsets -> the two level tokens of each."""
        raise NotImplementedError

    def price_of(self, offsets: np.ndarray, side: int, bb: int, ba: int,
                 tick: int) -> np.ndarray:
        """Vectorized inverse of price_offsets."""
        raise NotImplementedError

    def kind_tokens(self, etype: int, side: int) -> list[tuple[int, int]]:
        """(position, token) pairs that commit an event to (etype, side)."""
        raise NotImplementedError

    @functools.cached_property
    def lossless_table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every offset with an exact encoding, and its two level tokens."""
        off = np.arange(-EXACT_MAX + 1, EXACT_MAX, dtype=np.int64)
        a, b = self.level_pair(off)
        return off, a, b

    @functools.cached_property
    def far_table(self) -> list[tuple[int, int, int, int, int]]:
        """(first token, second token, sign, lowest magnitude, highest magnitude) per far bin."""
        hi = [*FAR_EDGES[1:].tolist(), 2**40]
        out = []
        for sign in (1, -1):
            for k, lo in enumerate(FAR_EDGES.tolist()):
                a, b = self.level_pair(np.array([sign * lo], dtype=np.int64))
                out.append((int(a[0]), int(b[0]), sign, int(lo), int(hi[k]) - 1))
        return out

    def encode_head(self, frame: pl.DataFrame, tick: int) -> np.ndarray:
        """(N, tokens_per_event - 2) tokens: everything before [size] [dt]."""
        raise NotImplementedError

    def decode_head(self, head: tuple[int, ...], bb: int, ba: int, tick: int,
                    sample_far: SampleFar) -> tuple[int, int, int]:
        """(event type, side, price) of an event from its head tokens."""
        raise NotImplementedError


class MidBlock(Layout):
    """Phase 1: [type] [side] [level_hi] [level_lo] [size] [dt]; ids unchanged from Phase 1."""

    name = "mid_block"
    fields = ("type", "side", "level_hi", "level_lo", "size", "dt")
    type0 = N_SPECIAL
    side0 = type0 + N_TYPES
    hi0 = side0 + N_SIDES
    per_sign = N_COARSE + N_FAR
    lo0 = hi0 + 2 * per_sign
    size0 = lo0 + LO
    dt0 = size0 + N_SIZE_BINS
    vocab_size = dt0 + N_DT_BINS

    def ranges(self) -> list[tuple[int, int]]:
        return [(self.type0, self.side0), (self.side0, self.hi0), (self.hi0, self.lo0),
                (self.lo0, self.size0), (self.size0, self.dt0), (self.dt0, self.vocab_size)]

    def conditional(self) -> dict[int, tuple[Callable[[int], int], list[tuple[int, int]]]]:
        def is_far(tok: int) -> int:
            return int((tok - self.hi0) % self.per_sign >= N_COARSE)

        return {3: (is_far, [(self.lo0, self.size0), (self.lo0, self.lo0 + 1)])}

    def far_magnitudes(self, frame: pl.DataFrame, tick: int) -> np.ndarray:
        m = np.abs(tick_offset(frame["price"].to_numpy(), frame["mid2"].to_numpy(), tick))
        return m[m >= EXACT_MAX]

    level_pos = (2, 3)

    def prefix_kind(self, prefix: tuple[int, ...]) -> tuple[int, int]:
        return prefix[0] - self.type0, prefix[1] - self.side0

    def price_offsets(self, price: np.ndarray, side: int, bb: int, ba: int,
                      tick: int) -> np.ndarray:
        return tick_offset(price, np.full_like(price, bb + ba), tick)

    def price_of(self, offsets: np.ndarray, side: int, bb: int, ba: int,
                 tick: int) -> np.ndarray:
        mid2 = bb + ba
        if mid2 % (2 * tick) == 0:
            return mid2 // 2 + offsets * tick
        lo = (mid2 // 2 // tick) * tick
        return lo + np.where(offsets > 0, offsets, offsets + 1) * tick

    def kind_tokens(self, etype: int, side: int) -> list[tuple[int, int]]:
        return [(0, self.type0 + etype), (1, self.side0 + side)]

    def level_pair(self, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mag = np.abs(offsets)
        exact = mag < EXACT_MAX
        hi = self.hi0 + (offsets < 0) * self.per_sign + np.where(exact, mag // LO,
                                                                 N_COARSE + _far_bin(mag))
        lo = self.lo0 + np.where(exact, mag % LO, 0)
        return hi, lo

    def encode_head(self, frame: pl.DataFrame, tick: int) -> np.ndarray:
        hi, lo = self.level_pair(
            tick_offset(frame["price"].to_numpy(), frame["mid2"].to_numpy(), tick))
        return np.stack([self.type0 + frame["type"].to_numpy(),
                         self.side0 + frame["side"].to_numpy(), hi, lo], axis=1)

    def decode_head(self, head: tuple[int, ...], bb: int, ba: int, tick: int,
                    sample_far: SampleFar) -> tuple[int, int, int]:
        t_type, t_side, t_hi, t_lo = head
        idx = t_hi - self.hi0
        sign = -1 if idx >= self.per_sign else 1
        idx %= self.per_sign
        mag = idx * LO + (t_lo - self.lo0) if idx < N_COARSE else sample_far(idx - N_COARSE,
                                                                              sign)
        return (t_type - self.type0, t_side - self.side0,
                price_from_tick_offset(sign * mag, bb + ba, tick))


class Touch(Layout):
    """Phase 2: [kind] [level] [level_fine] [size] [dt]."""

    name = "touch"
    fields = ("kind", "level", "level_fine", "size", "dt")
    EXACT_LO, EXACT_HI = -64, 447  # one-token offsets, inclusive
    n_exact = EXACT_HI - EXACT_LO + 1
    kind0 = N_SPECIAL
    level0 = kind0 + N_TYPES * N_SIDES
    coarse0 = level0 + n_exact
    far0 = coarse0 + 2 * N_COARSE
    fine0 = far0 + 2 * N_FAR
    null_fine = fine0 + LO
    size0 = null_fine + 1
    dt0 = size0 + N_SIZE_BINS
    vocab_size = dt0 + N_DT_BINS

    def ranges(self) -> list[tuple[int, int]]:
        return [(self.kind0, self.level0), (self.level0, self.fine0),
                (self.fine0, self.size0), (self.size0, self.dt0), (self.dt0, self.vocab_size)]

    def conditional(self) -> dict[int, tuple[Callable[[int], int], list[tuple[int, int]]]]:
        def needs_fine(tok: int) -> int:
            return int(self.coarse0 <= tok < self.far0)

        return {2: (needs_fine, [(self.null_fine, self.size0), (self.fine0, self.null_fine)])}

    def remap(self, d: np.ndarray, bb: np.ndarray | int, ba: np.ndarray | int,
              tick: int) -> np.ndarray:
        """Touch offset -> encoded offset, and back (an involution). Identity here."""
        return d

    def offsets(self, frame: pl.DataFrame, tick: int) -> np.ndarray:
        bb, ba = _ref_book(frame)
        d = touch_offset(frame["price"].to_numpy(), frame["side"].to_numpy(), bb, ba, tick)
        return self.remap(d, bb, ba, tick)

    def far_magnitudes(self, frame: pl.DataFrame, tick: int) -> np.ndarray:
        d = np.abs(self.offsets(frame, tick))
        return d[d >= EXACT_MAX]

    level_pos = (1, 2)

    def prefix_kind(self, prefix: tuple[int, ...]) -> tuple[int, int]:
        k = prefix[0] - self.kind0
        return k // 2, k % 2

    def price_offsets(self, price: np.ndarray, side: int, bb: int, ba: int,
                      tick: int) -> np.ndarray:
        d = (bb - price) // tick if side == BID else (price - ba) // tick
        return self.remap(d, bb, ba, tick)

    def price_of(self, offsets: np.ndarray, side: int, bb: int, ba: int,
                 tick: int) -> np.ndarray:
        d = self.remap(offsets, bb, ba, tick)
        return bb - d * tick if side == BID else ba + d * tick

    def kind_tokens(self, etype: int, side: int) -> list[tuple[int, int]]:
        return [(0, self.kind0 + 2 * etype + side)]

    def level_pair(self, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = offsets
        mag = np.abs(d)
        neg = (d < 0).astype(np.int64)
        exact = (d >= self.EXACT_LO) & (d <= self.EXACT_HI)
        near = mag < EXACT_MAX
        level = np.where(exact, self.level0 + d - self.EXACT_LO,
                         np.where(near, self.coarse0 + neg * N_COARSE + mag // LO,
                                  self.far0 + neg * N_FAR + _far_bin(mag)))
        fine = np.where(~exact & near, self.fine0 + mag % LO, self.null_fine)
        return level, fine

    def encode_head(self, frame: pl.DataFrame, tick: int) -> np.ndarray:
        level, fine = self.level_pair(self.offsets(frame, tick))
        kind = self.kind0 + 2 * frame["type"].to_numpy() + frame["side"].to_numpy()
        return np.stack([kind, level, fine], axis=1)

    def decode_head(self, head: tuple[int, ...], bb: int, ba: int, tick: int,
                    sample_far: SampleFar) -> tuple[int, int, int]:
        t_kind, t_level, t_fine = head
        k = t_kind - self.kind0
        etype, side = k // 2, k % 2
        if t_level < self.coarse0:
            d = t_level - self.level0 + self.EXACT_LO
        elif t_level < self.far0:
            idx = t_level - self.coarse0
            sign = -1 if idx >= N_COARSE else 1
            fine = t_fine - self.fine0 if t_fine < self.null_fine else 0
            d = sign * ((idx % N_COARSE) * LO + fine)
        else:
            idx = t_level - self.far0
            sign = -1 if idx >= N_FAR else 1
            d = sign * sample_far(idx % N_FAR, sign)
        d = int(self.remap(np.asarray(d, dtype=np.int64), bb, ba, tick))
        return etype, side, price_from_touch_offset(d, side, bb, ba, tick)


class TouchDt(Touch):
    """Phase 2 final: [dt] [kind] [level] [level_fine] [size], the touch tokens with dt
    first. Whether an event starts a new message decides which reference book its level is
    measured against, so with dt first the level's reference is known when it is sampled
    and the book mask needs no union over references (see generate.LevelConstraint)."""

    name = "touch_dt"
    perm = (4, 0, 1, 2, 3)
    fields = ("dt", "kind", "level", "level_fine", "size")
    level_pos = (2, 3)

    def ranges(self) -> list[tuple[int, int]]:
        r = super().ranges()
        return [r[i] for i in self.order]

    def conditional(self) -> dict[int, tuple[Callable[[int], int], list[tuple[int, int]]]]:
        return {int(self.inverse[k]): v for k, v in super().conditional().items()}

    def prefix_kind(self, prefix: tuple[int, ...]) -> tuple[int, int]:
        k = prefix[1] - self.kind0
        return k // 2, k % 2

    def kind_tokens(self, etype: int, side: int) -> list[tuple[int, int]]:
        return [(1, self.kind0 + 2 * etype + side)]


class TouchOpp(TouchDt):
    """touch_dt with inside-spread offsets counted from the *opposite* best. With a reference
    spread of S ticks, an inside offset d in [-(S-1), -1] is encoded as -(S + d): -1 is one
    tick from the opposite best, the price that closes a gap, whatever the gap's width.
    Offsets at or through the opposite best (d <= -S) and all others are unchanged, so the
    map is an involution and stays lossless. The reflection is capped at EXACT_MAX ticks."""

    name = "touch_opp"

    def remap(self, d: np.ndarray, bb: np.ndarray | int, ba: np.ndarray | int,
              tick: int) -> np.ndarray:
        s = np.minimum((np.asarray(ba) - np.asarray(bb)) // tick, EXACT_MAX)
        inside = (d < 0) & (d > -s)
        return np.where(inside, -(s + d), d)


LAYOUTS: dict[str, Layout] = {"mid_block": MidBlock(), "touch": Touch(), "touch_dt": TouchDt(),
                              "touch_opp": TouchOpp()}


class Tokenizer:
    def __init__(self, layout: Layout, tick: int, size_edges: np.ndarray, dt_edges: np.ndarray,
                 reservoirs: dict[str, list[list[int]]]) -> None:
        self.layout = layout
        self.tick = int(tick)
        self.size_edges = np.asarray(size_edges, dtype=np.int64)  # inner edges
        self.dt_edges = np.asarray(dt_edges, dtype=np.int64)  # inner edges for dt > 0
        self.reservoirs = reservoirs  # field -> bin -> sorted sample of train values

    @property
    def tokens_per_event(self) -> int:
        return self.layout.tokens_per_event

    @classmethod
    def fit(cls, frame: pl.DataFrame, layout: Layout | str = "touch", *,
            seed: int = 0) -> Tokenizer:
        """Fit size/dt bin edges and per-bin reservoirs on a (train) replay frame."""
        lay = LAYOUTS[layout] if isinstance(layout, str) else layout
        tick = int(np.gcd.reduce(frame["price"].to_numpy()))
        sizes = np.abs(frame["delta"].to_numpy())
        ts = frame["ts_ns"].to_numpy()
        dts = np.diff(ts, prepend=ts[0])
        tok = cls(lay, tick, _quantile_edges(sizes, N_SIZE_BINS),
                  _quantile_edges(dts[dts > 0], N_DT_BINS - 1), {})
        rng = np.random.default_rng(seed)
        far = lay.far_magnitudes(frame, tick)
        tok.reservoirs = {
            "far": _reservoirs(far, _far_bin(far), N_FAR, rng),
            "size": _reservoirs(sizes, tok.size_bin(sizes), N_SIZE_BINS, rng),
            "dt": _reservoirs(dts, tok.dt_bin(dts), N_DT_BINS, rng),
        }
        return tok

    def size_bin(self, s: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.size_edges, s, side="right")

    def dt_bin(self, dt: np.ndarray) -> np.ndarray:
        return np.where(dt <= 0, 0, 1 + np.searchsorted(self.dt_edges, dt, side="right"))

    def encode(self, frame: pl.DataFrame, prev_ts: int | None = None) -> np.ndarray:
        """Tokens for the events of a replay frame, shape (N * tokens_per_event,)."""
        ts = frame["ts_ns"].to_numpy()
        dts = np.diff(ts, prepend=ts[0] if prev_ts is None else prev_ts)
        head = self.layout.encode_head(frame, self.tick)
        size = self.layout.size0 + self.size_bin(np.abs(frame["delta"].to_numpy()))
        dt = self.layout.dt0 + self.dt_bin(dts)
        ev = np.concatenate([head, size[:, None], dt[:, None]], axis=1).astype(np.int64)
        return ev[:, self.layout.order].reshape(-1)

    def encode_spread(self, frame: pl.DataFrame) -> np.ndarray:
        """Per-token model input aligned with `encode`: the spread bucket of the reference
        book each event is measured against, repeated over the event's tokens. Known at
        generation as soon as the event's dt is sampled (dt-first layouts only)."""
        b = spread_bucket(frame["spread"].to_numpy() // self.tick)
        return np.repeat(b, self.tokens_per_event)

    def encode_activity(self, frame: pl.DataFrame) -> np.ndarray:
        """Per-token model input aligned with `encode`: the activity bucket of each event
        (`activity_per_event`), repeated over its tokens. Known once dt is sampled."""
        return np.repeat(activity_per_event(frame["ts_ns"].to_numpy()), self.tokens_per_event)

    def sample(self, fld: str, b: int, rng: np.random.Generator) -> int:
        """A value inside bin `b` of field `fld` ("far", "size", "dt") from the train reservoir."""
        res = self.reservoirs[fld][b]
        if res:
            return int(res[rng.integers(len(res))])
        if fld == "far":  # bin never seen in train: uniform inside it
            lo = int(FAR_EDGES[b])
            hi = int(FAR_EDGES[b + 1]) if b + 1 < N_FAR else 2 * lo
            return int(rng.integers(lo, hi))
        if fld == "size":
            return int(np.concatenate([[1], self.size_edges])[b])
        return 0 if b == 0 else int(np.concatenate([[1], self.dt_edges])[b - 1])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "version": 4, "layout": self.layout.name, "tick": self.tick,
            "vocab_size": self.layout.vocab_size, "far_edges": FAR_EDGES.tolist(),
            "size_edges": self.size_edges.tolist(), "dt_edges": self.dt_edges.tolist(),
            "reservoirs": self.reservoirs}))

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        d = json.loads(Path(path).read_text())
        version = d.get("version")
        if version not in (3, 4) or d["far_edges"] != FAR_EDGES.tolist():
            raise ValueError(f"{path}: written by an incompatible tokenizer version")
        layout = LAYOUTS[d.get("layout", "mid_block")]  # v3 files are Phase 1 (mid_block)
        if d["vocab_size"] != layout.vocab_size:
            raise ValueError(f"{path}: vocab size {d['vocab_size']} != {layout.vocab_size}")
        return cls(layout, d["tick"], np.array(d["size_edges"]), np.array(d["dt_edges"]),
                   d["reservoirs"])


def _quantile_edges(x: np.ndarray, nbins: int) -> np.ndarray:
    """nbins-1 inner edges at log-quantiles of positive x. Duplicate edges (discrete data) are
    replaced by doubling edges above the max, so the bin count is fixed."""
    x = x[x > 0]
    q = np.quantile(np.log(x), np.linspace(0, 1, nbins + 1)[1:-1])
    edges = np.unique(np.ceil(np.exp(q)).astype(np.int64))
    if len(edges) < nbins - 1:
        top = max(int(edges[-1]) if len(edges) else 1, int(x.max()), 1)
        edges = np.concatenate([edges, top * 2 ** np.arange(1, nbins - len(edges))])
    return edges[: nbins - 1]


def _reservoirs(values: np.ndarray, bins: np.ndarray, nbins: int,
                rng: np.random.Generator) -> list[list[int]]:
    out = []
    for b in range(nbins):
        v = values[bins == b]
        if len(v) > RESERVOIR:
            v = rng.choice(v, RESERVOIR, replace=False)
        out.append(sorted(int(x) for x in v))
    return out


# ---------------------------------------------------------------------------------------
@dataclass
class SimStats:
    events: int = 0
    unmatched: int = 0  # INC/DEC/DEL with an empty side (dropped)
    snapped: int = 0  # INC/DEC/DEL at a price with no level, applied to the nearest level
    add_collisions: int = 0  # ADD at a price that already has a level (applied as INC)
    dec_clipped: int = 0  # DEC whose size was >= the level's size (halved instead)
    uncrossed: int = 0  # opposite levels removed at group end because the book crossed
    one_sided: int = 0  # events skipped because a side of the reference book was empty
    crossed_groups: int = 0  # messages that ended with the book crossed (before repair)
    far_resolved: int = 0  # masked: far-bin INC/DEC/DEL mapped to an existing level
    crossing_adds: int = 0  # ADDs at or through the opposite best of the live book
    far_redrawn: int = 0  # full mask: far-bin ADD magnitude redrawn to a free, uncrossed price

    def invalid(self) -> int:
        """Events and message ends a real book can't produce (target 0 under the full mask).
        dec_clipped is a size repair, not a book-state one, and is reported separately."""
        return (self.unmatched + self.snapped + self.add_collisions + self.crossing_adds
                + self.one_sided + self.crossed_groups)


MASKS = ("none", "levels", "full")


class Simulator:
    """Decodes a token stream into TickVault-style events against a live book.

    `events()` starts with a snapshot of the starting book, so counterflow.book.replay
    rebuilds exactly the book the simulator saw. Generated streams can be inconsistent with
    the book (a DEL of a missing level, a crossed book); every such repair is counted in
    `stats` and reported, never hidden.
    """

    def __init__(self, tok: Tokenizer, book: Book, start_ts: int, seed: int = 0,
                 mask: str = "none") -> None:
        """mask: how the tokens were sampled (see generate.LevelConstraint). A far-bin level
        token names a range of prices, and the decoder picks one: with "levels" or "full" an
        INC/DEC/DEL takes an existing level in that range, and with "full" an ADD takes a free
        price that does not cross. With "none" both draw from the train reservoir."""
        assert mask in MASKS
        self.tok = tok
        self.mask = mask
        self.book = book
        self.ts = start_ts
        self.rng = np.random.default_rng(seed)
        self.ref = (book.best_bid(), book.best_ask())
        self.stats = SimStats()
        self.last_cross_side: int | None = None
        self.rows: dict[str, list[int]] = {k: [] for k in
                                           ("side", "flags", "price", "size", "exchange_ts_ns")}
        self.snapshot = self._snapshot_rows()
        self._pending: tuple[int, int, int, int] | None = None  # (etype, side, bb, ba)
        self._sample_far: SampleFar = self._far

    def _far(self, b: int, sign: int) -> int:
        """Far-bin magnitude for the event being decoded (see `mask` in __init__)."""
        p = self._pending
        if p is not None and self.mask != "none" and p[0] != EventType.ADD:
            _, side, bb, ba = p
            prices = self.book.arrays(side)[0]
            off = self.tok.layout.price_offsets(prices, side, bb, ba, self.tok.tick)
            mags = np.abs(off)
            ok = (np.sign(off) == sign) & (mags >= EXACT_MAX) & (_far_bin(mags) == b)
            if ok.any():
                self.stats.far_resolved += 1
                return int(self.rng.choice(mags[ok]))
        mag = self.tok.sample("far", b, self.rng)
        if p is not None and self.mask == "full" and p[0] == EventType.ADD:
            _, side, bb, ba = p
            if not self.add_ok(side, self._far_price(side, sign * mag, bb, ba)):
                lo, hi = next((lo, hi) for _, _, sg, lo, hi in self.tok.layout.far_table
                              if sg == sign and _far_bin(np.array([lo]))[0] == b)
                tries = self.rng.integers(lo, min(hi, 2 * lo) + 1, size=64)
                res = np.asarray(self.tok.reservoirs["far"][b], dtype=np.int64)
                for m in [*self.rng.permutation(res), *tries]:
                    if self.add_ok(side, self._far_price(side, sign * int(m), bb, ba)):
                        self.stats.far_redrawn += 1
                        return int(m)
        return mag

    def _far_price(self, side: int, off: int, bb: int, ba: int) -> int:
        lay = self.tok.layout
        return int(lay.price_of(np.array([off], dtype=np.int64), side, bb, ba, self.tok.tick)[0])

    def add_ok(self, side: int, price: int) -> bool:
        """An ADD a real book allows: a free price strictly inside the opposite best."""
        if price <= 0 or self.book.size_at(side, price):
            return False
        opp = self.book.best_ask() if side == BID else self.book.best_bid()
        return opp is None or (price < opp if side == BID else price > opp)

    def _snapshot_rows(self) -> pl.DataFrame:
        rows: dict[str, list[int]] = {k: [] for k in self.rows}
        for side in (BID, ASK):
            for p, s in self.book.sides[side].items():
                rows["side"].append(side)
                rows["flags"].append(1 | (4 if not rows["flags"] else 0))
                rows["price"].append(int(p))
                rows["size"].append(int(s))
                rows["exchange_ts_ns"].append(self.ts)
        return pl.DataFrame(rows, schema={k: pl.Int64 for k in rows})

    def _emit(self, side: int, price: int, size: int) -> None:
        for k, v in zip(self.rows, (side, 0, price, size, self.ts), strict=True):
            self.rows[k].append(v)

    def close_group(self) -> None:
        """Real books never end a message crossed. If this group did, the side that crossed
        last takes out the opposite levels it went through (written as explicit DELs)."""
        bb, ba = self.book.best_bid(), self.book.best_ask()
        if bb is not None and ba is not None and bb >= ba:
            self.stats.crossed_groups += 1
            side = self.last_cross_side if self.last_cross_side is not None else BID
            for p in self.book.uncross(side, bb if side == BID else ba):
                self.stats.uncrossed += 1
                self._emit(1 - side, p, 0)
        self.last_cross_side = None

    def ref_if_new_group(self) -> tuple[int | None, int | None, int, int, int]:
        """The reference best bid/ask an event would get if it started a new message (after the
        end-of-message uncross repair), without changing the book. Also returns the side and
        inclusive price range [lo, hi] that the repair would remove (empty when lo > hi)."""
        bb, ba = self.book.best_bid(), self.book.best_ask()
        if bb is None or ba is None or bb < ba:
            return bb, ba, ASK, 1, 0
        side = self.last_cross_side if self.last_cross_side is not None else BID
        if side == BID:  # bids take out asks <= bb
            asks = self.book.sides[ASK]
            i = asks.bisect_right(bb)
            return bb, (int(asks.keys()[i]) if i < len(asks) else None), ASK, -(2**62), bb
        bids = self.book.sides[BID]  # asks take out bids >= ba
        i = bids.bisect_left(ba)
        return (int(bids.keys()[i - 1]) if i > 0 else None), ba, BID, ba, 2**62

    def step(self, tokens: np.ndarray | list[int]) -> None:
        """Apply one event given its tokens."""
        lay = self.tok.layout
        ext = tuple(int(x) for x in tokens)
        toks = tuple(ext[j] for j in lay.inverse)  # internal order: [*head, size, dt]
        dbin = toks[-1] - lay.dt0
        if dbin > 0:
            self.close_group()
            self.ts += self.tok.sample("dt", dbin, self.rng)
            self.ref = (self.book.best_bid(), self.book.best_ask())
        bb, ba = self.ref
        if bb is None or ba is None:
            self.stats.one_sided += 1
            return
        self.stats.events += 1
        self._pending = (*lay.prefix_kind(ext[: lay.level_pos[0]]), bb, ba)
        etype, side, price = lay.decode_head(toks[:-2], bb, ba, self.tok.tick, self._sample_far)
        self._pending = None
        qty = max(self.tok.sample("size", toks[-2] - lay.size0, self.rng), 1)
        prev = self.book.size_at(side, price)
        if etype == EventType.ADD:
            if prev:
                self.stats.add_collisions += 1
            elif not self.add_ok(side, price):
                self.stats.crossing_adds += 1
            new = prev + qty
        else:
            if prev == 0:
                near = self.book.nearest(side, price)
                if near is None:
                    self.stats.unmatched += 1
                    return
                self.stats.snapped += 1
                price, prev = near, self.book.size_at(side, near)
            if etype == EventType.INC:
                new = prev + qty
            elif etype == EventType.DEC:
                if qty >= prev:  # a DEC never removes the level; only DEL does
                    self.stats.dec_clipped += 1
                    new = max(prev // 2, 1)
                else:
                    new = prev - qty
            else:
                new = 0
        self.book.apply(side, price, new)
        self._emit(side, price, new)
        nb, na = self.book.best_bid(), self.book.best_ask()
        if new > 0 and nb is not None and na is not None and nb >= na:
            self.last_cross_side = side

    def events(self) -> pl.DataFrame:
        """Snapshot of the starting book followed by every generated event."""
        self.close_group()
        gen = pl.DataFrame(self.rows, schema={k: pl.Int64 for k in self.rows})
        return pl.concat([self.snapshot, gen])
