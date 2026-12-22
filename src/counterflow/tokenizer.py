"""Event tokenizer: 6 tokens per event. Full vocabulary and rationale: docs/tokenizer.md.

    [type] [side] [level_hi] [level_lo] [size] [dt]

- type : ADD / INC / DEC / DEL, derived by diffing against the book (counterflow.book).
- side : BID / ASK.
- level: signed ticks from the reference mid, m = ceil(|2p - mid2| / (2 tick)) * sign(p - mid),
         where the reference mid is the book at the end of the previous timestamp group.
         |m| < 65536 is lossless: level_hi = (sign, |m| // 256), level_lo = |m| % 256.
         Beyond that, level_hi is one of the far log bins per sign and level_lo is 0.
         Lossless matters: Coinbase books are sparse near the touch, and a level placed a few
         ticks off its real price becomes the touch once the mid walks onto it (measured in
         docs/tokenizer.md: binned prices turned a 1-tick median spread into 29 ticks).
- size : |size change| in fixed-point units, log-quantile bins fitted on train.
- dt   : exchange-time delta to the previous event: one token for 0 (same message), then
         log-quantile bins fitted on train.

Size, dt and far-level bins lose information. Decoding samples a value from a reservoir of
train values that fell in the same bin, so marginals survive; see `Simulator`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from counterflow.book import ASK, BID, Book, EventType

TOKENS_PER_EVENT = 6
FIELDS = ("type", "side", "level_hi", "level_lo", "size", "dt")
N_TYPES = 4
N_SIDES = 2
LO = 256  # level_lo radix
N_COARSE = 256  # level_hi coarse values per sign: |m| < LO * N_COARSE = 65536 is exact
EXACT_MAX = LO * N_COARSE
FAR_BINS = 12
FAR_MAX = 2**23  # ticks; the last far bin is open-ended
FAR_EDGES = np.unique(np.round(np.geomspace(EXACT_MAX, FAR_MAX, FAR_BINS)).astype(np.int64))
N_HI = 2 * (N_COARSE + len(FAR_EDGES))  # per sign: coarse values, then far bins
N_SIZE_BINS = 32
N_DT_BINS = 32  # includes the dt == 0 token
RESERVOIR = 512

PAD, BOS = 0, 1
N_SPECIAL = 2


@dataclass(frozen=True)
class Vocab:
    """Token id layout. Each field owns a contiguous range."""

    type0: int = N_SPECIAL
    side0: int = type0 + N_TYPES
    hi0: int = side0 + N_SIDES
    lo0: int = hi0 + N_HI
    size0: int = lo0 + LO
    dt0: int = size0 + N_SIZE_BINS
    size: int = dt0 + N_DT_BINS

    def ranges(self) -> list[tuple[int, int]]:
        """Token range [lo, hi) allowed at each of the 6 positions of an event."""
        return [(self.type0, self.side0), (self.side0, self.hi0), (self.hi0, self.lo0),
                (self.lo0, self.size0), (self.size0, self.dt0), (self.dt0, self.size)]


VOCAB = Vocab()
_PER_SIGN = N_COARSE + len(FAR_EDGES)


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


def _far_bin(mag: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(FAR_EDGES, mag, side="right") - 1, 0, len(FAR_EDGES) - 1)


def level_tokens(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed tick offsets -> (level_hi, level_lo) token ids."""
    mag = np.abs(m)
    neg = (m < 0).astype(np.int64)
    exact = mag < EXACT_MAX
    hi_idx = np.where(exact, mag // LO, N_COARSE + _far_bin(mag))
    hi = VOCAB.hi0 + neg * _PER_SIGN + hi_idx
    lo = VOCAB.lo0 + np.where(exact, mag % LO, 0)
    return hi, lo


def far_bin_of(hi_token: int) -> int | None:
    """Far-bin index if a level_hi token is a far bin, else None."""
    idx = (hi_token - VOCAB.hi0) % _PER_SIGN
    return idx - N_COARSE if idx >= N_COARSE else None


class Tokenizer:
    def __init__(self, tick: int, size_edges: np.ndarray, dt_edges: np.ndarray,
                 reservoirs: dict[str, list[list[int]]]) -> None:
        self.tick = int(tick)
        self.size_edges = np.asarray(size_edges, dtype=np.int64)  # inner edges
        self.dt_edges = np.asarray(dt_edges, dtype=np.int64)  # inner edges for dt > 0
        self.reservoirs = reservoirs  # field -> bin -> sorted sample of train values

    @classmethod
    def fit(cls, frame: pl.DataFrame, *, seed: int = 0) -> Tokenizer:
        """Fit size/dt bin edges and per-bin reservoirs on a (train) replay frame."""
        tick = int(np.gcd.reduce(frame["price"].to_numpy()))
        sizes = np.abs(frame["delta"].to_numpy())
        ts = frame["ts_ns"].to_numpy()
        dts = np.diff(ts, prepend=ts[0])
        tok = cls(tick, _quantile_edges(sizes, N_SIZE_BINS),
                  _quantile_edges(dts[dts > 0], N_DT_BINS - 1), {})
        rng = np.random.default_rng(seed)
        mags = np.abs(tick_offset(frame["price"].to_numpy(), frame["mid2"].to_numpy(), tick))
        mags = mags[mags >= EXACT_MAX]
        tok.reservoirs = {
            "far": _reservoirs(mags, _far_bin(mags), len(FAR_EDGES), rng),
            "size": _reservoirs(sizes, tok.size_bin(sizes), N_SIZE_BINS, rng),
            "dt": _reservoirs(dts, tok.dt_bin(dts), N_DT_BINS, rng),
        }
        return tok

    def size_bin(self, s: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.size_edges, s, side="right")

    def dt_bin(self, dt: np.ndarray) -> np.ndarray:
        return np.where(dt <= 0, 0, 1 + np.searchsorted(self.dt_edges, dt, side="right"))

    def encode(self, frame: pl.DataFrame, prev_ts: int | None = None) -> np.ndarray:
        """Tokens for the events of a replay frame, shape (N * 6,)."""
        ts = frame["ts_ns"].to_numpy()
        dts = np.diff(ts, prepend=ts[0] if prev_ts is None else prev_ts)
        m = tick_offset(frame["price"].to_numpy(), frame["mid2"].to_numpy(), self.tick)
        hi, lo = level_tokens(m)
        out = np.empty((frame.height, TOKENS_PER_EVENT), dtype=np.int64)
        out[:, 0] = VOCAB.type0 + frame["type"].to_numpy()
        out[:, 1] = VOCAB.side0 + frame["side"].to_numpy()
        out[:, 2] = hi
        out[:, 3] = lo
        out[:, 4] = VOCAB.size0 + self.size_bin(np.abs(frame["delta"].to_numpy()))
        out[:, 5] = VOCAB.dt0 + self.dt_bin(dts)
        return out.reshape(-1)

    def sample(self, fld: str, b: int, rng: np.random.Generator) -> int:
        """A value inside bin `b` of field `fld` ("far", "size", "dt") from the train reservoir."""
        res = self.reservoirs[fld][b]
        if res:
            return int(res[rng.integers(len(res))])
        if fld == "far":  # bin never seen in train: uniform inside it
            lo = int(FAR_EDGES[b])
            hi = int(FAR_EDGES[b + 1]) if b + 1 < len(FAR_EDGES) else 2 * lo
            return int(rng.integers(lo, hi))
        if fld == "size":
            return int(np.concatenate([[1], self.size_edges])[b])
        return 0 if b == 0 else int(np.concatenate([[1], self.dt_edges])[b - 1])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "version": 3, "tick": self.tick, "vocab_size": VOCAB.size,
            "far_edges": FAR_EDGES.tolist(), "size_edges": self.size_edges.tolist(),
            "dt_edges": self.dt_edges.tolist(), "reservoirs": self.reservoirs}))

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        d = json.loads(Path(path).read_text())
        if d.get("version") != 3 or d["far_edges"] != FAR_EDGES.tolist():
            raise ValueError(f"{path}: written by an incompatible tokenizer version")
        return cls(d["tick"], np.array(d["size_edges"]), np.array(d["dt_edges"]),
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


class Simulator:
    """Decodes a token stream into TickVault-style events against a live book.

    `events()` starts with a snapshot of the starting book, so counterflow.book.replay
    rebuilds exactly the book the simulator saw. Generated streams can be inconsistent with
    the book (a DEL of a missing level, a crossed book); every such repair is counted in
    `stats` and reported, never hidden.
    """

    def __init__(self, tok: Tokenizer, book: Book, start_ts: int, seed: int = 0) -> None:
        self.tok = tok
        self.book = book
        self.ts = start_ts
        self.rng = np.random.default_rng(seed)
        self.ref = (book.best_bid(), book.best_ask())
        self.stats = SimStats()
        self.last_cross_side: int | None = None
        self.rows: dict[str, list[int]] = {k: [] for k in
                                           ("side", "flags", "price", "size", "exchange_ts_ns")}
        self.snapshot = self._snapshot_rows()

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
            side = self.last_cross_side if self.last_cross_side is not None else BID
            for p in self.book.uncross(side, bb if side == BID else ba):
                self.stats.uncrossed += 1
                self._emit(1 - side, p, 0)
        self.last_cross_side = None

    def step(self, tokens: np.ndarray | list[int]) -> None:
        """Apply one event given its 6 token ids."""
        t_type, t_side, t_hi, t_lo, t_size, t_dt = (int(x) for x in tokens)
        etype, side = t_type - VOCAB.type0, t_side - VOCAB.side0
        dbin = t_dt - VOCAB.dt0
        if dbin > 0:
            self.close_group()
            self.ts += self.tok.sample("dt", dbin, self.rng)
            self.ref = (self.book.best_bid(), self.book.best_ask())
        bb, ba = self.ref
        if bb is None or ba is None:
            self.stats.one_sided += 1
            return
        self.stats.events += 1
        hi_idx = t_hi - VOCAB.hi0
        sign = -1 if hi_idx >= _PER_SIGN else 1
        far = far_bin_of(t_hi)
        if far is None:
            mag = (hi_idx % _PER_SIGN) * LO + (t_lo - VOCAB.lo0)
        else:
            mag = self.tok.sample("far", far, self.rng)
        price = price_from_tick_offset(sign * mag, bb + ba, self.tok.tick)
        qty = max(self.tok.sample("size", t_size - VOCAB.size0, self.rng), 1)
        prev = self.book.size_at(side, price)
        if etype == EventType.ADD:
            if prev:
                self.stats.add_collisions += 1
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
