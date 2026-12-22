from pathlib import Path

import numpy as np
import polars as pl
import pytest
from synth import TICK, random_stream

from counterflow.book import book_at, replay
from counterflow.tokenizer import (
    EXACT_MAX,
    FAR_EDGES,
    N_DT_BINS,
    N_SIZE_BINS,
    TOKENS_PER_EVENT,
    VOCAB,
    Simulator,
    Tokenizer,
    _quantile_edges,
    far_bin_of,
    level_tokens,
    price_from_tick_offset,
    tick_offset,
)


@pytest.mark.parametrize("seed", range(5))
def test_tick_offset_roundtrip(seed: int) -> None:
    rng = np.random.default_rng(seed)
    bb = rng.integers(10_000, 10_000_000, 2000) * TICK
    spread = rng.integers(1, 50, 2000) * TICK
    mid2 = 2 * bb + spread
    price = (bb // TICK + rng.integers(-5000, 5000, 2000)) * TICK
    m = tick_offset(price, mid2, TICK)
    back = [price_from_tick_offset(int(a), int(b), TICK) for a, b in zip(m, mid2, strict=True)]
    assert back == price.tolist()


def test_touch_offsets() -> None:
    # 1-tick spread: best bid is -1, best ask is +1
    bb, ba = 100 * TICK, 101 * TICK
    m = tick_offset(np.array([bb, ba, ba + 2 * TICK]), np.array([bb + ba] * 3), TICK)
    assert m.tolist() == [-1, 1, 3]
    # 2-tick spread: the mid is on the grid and gets offset 0
    m = tick_offset(np.array([101 * TICK]), np.array([202 * TICK]), TICK)
    assert m.tolist() == [0]


def test_level_tokens_exact_and_far() -> None:
    m = np.array([0, 1, -1, 255, 256, -65535, 65536, -10**7])
    hi, lo = level_tokens(m)
    assert np.all((hi >= VOCAB.hi0) & (hi < VOCAB.lo0))
    assert np.all((lo >= VOCAB.lo0) & (lo < VOCAB.size0))
    for k in range(6):  # exact: hi/lo determine m
        assert far_bin_of(int(hi[k])) is None
    assert far_bin_of(int(hi[6])) == 0
    assert far_bin_of(int(hi[7])) == len(FAR_EDGES) - 1
    assert len(set(zip(hi[:6].tolist(), lo[:6].tolist(), strict=True))) == 6
    assert EXACT_MAX == 65536


def test_quantile_edges_fixed_count() -> None:
    rng = np.random.default_rng(0)
    assert len(_quantile_edges(rng.lognormal(10, 2, 10_000).astype(np.int64), 32)) == 31
    assert len(_quantile_edges(np.array([5] * 100 + [7] * 3), 32)) == 31  # discrete data


def test_encode_ranges_and_grammar() -> None:
    f = replay(random_stream(seed=1)).frame
    tok = Tokenizer.fit(f)
    x = tok.encode(f).reshape(-1, TOKENS_PER_EVENT)
    for pos, (lo, hi) in enumerate(VOCAB.ranges()):
        assert np.all((x[:, pos] >= lo) & (x[:, pos] < hi)), pos
    assert x[:, 4].max() - VOCAB.size0 < N_SIZE_BINS
    assert x[:, 5].max() - VOCAB.dt0 < N_DT_BINS
    # dt == 0 token exactly for events sharing the previous event's timestamp
    same = np.diff(f["ts_ns"].to_numpy(), prepend=f["ts_ns"][0]) == 0
    assert np.array_equal(x[:, 5] == VOCAB.dt0, same)


def test_save_load(tmp_path: Path) -> None:
    f = replay(random_stream(seed=2)).frame
    tok = Tokenizer.fit(f)
    tok.save(tmp_path / "t.json")
    tok2 = Tokenizer.load(tmp_path / "t.json")
    assert np.array_equal(tok.encode(f), tok2.encode(f))
    assert tok2.tick == TICK


@pytest.mark.parametrize("sparse", [True, False])
def test_simulator_reproduces_real_tokens(sparse: bool) -> None:
    """Decoding the tokens of a real stream must rebuild the same top of book at every
    message end (prices are lossless near the mid; sizes are sampled, so only prices and the
    book's shape are compared)."""
    ev = random_stream(n_msgs=600, seed=4, sparse=sparse)
    r = replay(ev)
    f = r.frame
    cut = int(f["ts_ns"][f.height // 2])
    train = f.filter(pl.col("ts_ns") < cut)
    test = f.filter(pl.col("ts_ns") >= cut)
    tok = Tokenizer.fit(train)
    sim = Simulator(tok, book_at(ev, cut), int(train["ts_ns"][-1]))
    for row in tok.encode(test, prev_ts=int(train["ts_ns"][-1])).reshape(-1, 6):
        sim.step(row)
    # decoded timestamps are sampled from dt bins, so compare message by message: the
    # decoded stream's first state is its starting snapshot
    got = replay(sim.events()).states[1:]
    want = r.states.filter(pl.col("ts_ns") >= cut)
    assert sim.stats.unmatched == 0 and sim.stats.uncrossed == 0
    assert got.height == want.height
    assert got["best_bid"].to_list() == want["best_bid"].to_list()
    assert got["best_ask"].to_list() == want["best_ask"].to_list()
