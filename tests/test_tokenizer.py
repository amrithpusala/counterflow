import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from synth import TICK, random_stream

from counterflow.book import ASK, BID, book_at, replay
from counterflow.tokenizer import (
    EXACT_MAX,
    LAYOUTS,
    N_DT_BINS,
    N_SIZE_BINS,
    MidBlock,
    Simulator,
    Tokenizer,
    Touch,
    _quantile_edges,
    price_from_tick_offset,
    price_from_touch_offset,
    tick_offset,
    touch_offset,
)

ALL = sorted(LAYOUTS)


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


def test_touch_offset_roundtrip_and_sign() -> None:
    rng = np.random.default_rng(0)
    bb = rng.integers(10_000, 10_000_000, 2000) * TICK
    ba = bb + rng.integers(1, 50, 2000) * TICK
    side = rng.integers(0, 2, 2000)
    price = np.where(side == BID, bb, ba) + rng.integers(-3000, 3000, 2000) * TICK
    d = touch_offset(price, side, bb, ba, TICK)
    back = [price_from_touch_offset(int(x), int(s), int(b), int(a), TICK)
            for x, s, b, a in zip(d, side, bb, ba, strict=True)]
    assert back == price.tolist()
    # at the touch = 0; deeper = positive; inside the spread = negative, for both sides
    one = np.array([1])
    bb1, ba1 = 100 * TICK, 103 * TICK
    assert touch_offset(100 * TICK * one, BID * one, bb1, ba1, TICK) == 0
    assert touch_offset(98 * TICK * one, BID * one, bb1, ba1, TICK) == 2
    assert touch_offset(101 * TICK * one, BID * one, bb1, ba1, TICK) == -1
    assert touch_offset(105 * TICK * one, ASK * one, bb1, ba1, TICK) == 2
    assert touch_offset(102 * TICK * one, ASK * one, bb1, ba1, TICK) == -1


def _frame(price: list[int], side: list[int], bb: int, ba: int) -> pl.DataFrame:
    n = len(price)
    return pl.DataFrame({"price": price, "side": side, "type": [0] * n,
                         "mid2": [bb + ba] * n, "spread": [ba - bb] * n})


def test_touch_level_tokens() -> None:
    lay = Touch()
    bb, ba = 100_000 * TICK, 100_001 * TICK
    d = [0, -64, 447, 448, -65, 65535, -65535, 65536, -10**7]
    price = [bb - x * TICK for x in d]
    head = lay.encode_head(_frame(price, [BID] * len(d), bb, ba), TICK)
    level, fine = head[:, 1], head[:, 2]
    assert (fine[:3] == lay.null_fine).all() and (level[:3] < lay.coarse0).all()  # one token
    assert ((level[3:7] >= lay.coarse0) & (level[3:7] < lay.far0)).all()  # coarse + fine
    assert ((fine[3:7] >= lay.fine0) & (fine[3:7] < lay.null_fine)).all()
    assert (level[7:] >= lay.far0).all() and (fine[7:] == lay.null_fine).all()  # far bins
    for i in range(7):  # every non-far offset decodes exactly
        _, side, p = lay.decode_head(tuple(int(x) for x in head[i]), bb, ba, TICK,
                                     lambda b: 0)
        assert side == BID and p == price[i]


def test_kind_token_merges_type_and_side() -> None:
    lay = Touch()
    f = pl.DataFrame({"price": [5 * TICK] * 8, "side": [0, 1] * 4,
                      "type": [0, 0, 1, 1, 2, 2, 3, 3], "mid2": [11 * TICK] * 8,
                      "spread": [TICK] * 8})
    head = lay.encode_head(f, TICK)
    assert sorted(set(head[:, 0].tolist())) == list(range(lay.kind0, lay.kind0 + 8))
    for row, t, s in zip(head, f["type"], f["side"], strict=True):
        et, sd, _ = lay.decode_head(tuple(int(x) for x in row), 5 * TICK, 6 * TICK, TICK,
                                    lambda b: 0)
        assert (et, sd) == (t, s)


def test_layout_ids_are_disjoint_and_cover_vocab() -> None:
    for lay in LAYOUTS.values():
        ranges = lay.ranges()
        assert len(ranges) == lay.tokens_per_event
        ids = np.concatenate([np.arange(lo, hi) for lo, hi in ranges])
        assert len(ids) == len(set(ids.tolist())) == lay.vocab_size - 2
        assert ranges[lay.size_pos] == (lay.size0, lay.dt0)
        assert ranges[lay.dt_pos][0] == lay.dt0


def test_touch_dt_is_touch_with_dt_first() -> None:
    f = replay(random_stream(seed=1)).frame
    a = Tokenizer.fit(f, "touch").encode(f).reshape(-1, 5)
    b = Tokenizer.fit(f, "touch_dt").encode(f).reshape(-1, 5)
    assert np.array_equal(b, a[:, [4, 0, 1, 2, 3]])
    assert LAYOUTS["touch_dt"].dt_pos == 0 and LAYOUTS["touch_dt"].level_pos == (2, 3)


def test_phase1_ids_unchanged() -> None:
    lay = MidBlock()  # the Phase 1 checkpoint depends on these ids
    assert (lay.type0, lay.side0, lay.hi0, lay.lo0, lay.size0, lay.dt0, lay.vocab_size) == (
        2, 6, 8, 544, 800, 832, 864)
    assert EXACT_MAX == 65536


def test_quantile_edges_fixed_count() -> None:
    rng = np.random.default_rng(0)
    assert len(_quantile_edges(rng.lognormal(10, 2, 10_000).astype(np.int64), 32)) == 31
    assert len(_quantile_edges(np.array([5] * 100 + [7] * 3), 32)) == 31  # discrete data


@pytest.mark.parametrize("layout", ALL)
def test_encode_ranges_and_grammar(layout: str) -> None:
    f = replay(random_stream(seed=1)).frame
    tok = Tokenizer.fit(f, layout)
    lay = tok.layout
    x = tok.encode(f).reshape(-1, lay.tokens_per_event)
    for pos, (lo, hi) in enumerate(lay.ranges()):
        assert np.all((x[:, pos] >= lo) & (x[:, pos] < hi)), pos
    for pos, (classify, ranges) in lay.conditional().items():  # conditional grammar holds
        for prev, tokv in zip(x[:, pos - 1], x[:, pos], strict=True):
            lo, hi = ranges[classify(int(prev))]
            assert lo <= tokv < hi
    assert x[:, lay.size_pos].max() - lay.size0 < N_SIZE_BINS
    assert x[:, lay.dt_pos].max() - lay.dt0 < N_DT_BINS
    same = np.diff(f["ts_ns"].to_numpy(), prepend=f["ts_ns"][0]) == 0
    assert np.array_equal(x[:, lay.dt_pos] == lay.dt0, same)


@pytest.mark.parametrize("layout", ALL)
def test_save_load(tmp_path: Path, layout: str) -> None:
    f = replay(random_stream(seed=2)).frame
    tok = Tokenizer.fit(f, layout)
    tok.save(tmp_path / "t.json")
    tok2 = Tokenizer.load(tmp_path / "t.json")
    assert tok2.layout.name == layout and tok2.tick == TICK
    assert np.array_equal(tok.encode(f), tok2.encode(f))


def test_load_phase1_v3_file(tmp_path: Path) -> None:
    f = replay(random_stream(seed=3)).frame
    Tokenizer.fit(f, "mid_block").save(tmp_path / "t.json")
    d = json.loads((tmp_path / "t.json").read_text())
    d["version"] = 3
    del d["layout"]  # Phase 1 files have no layout key
    (tmp_path / "v3.json").write_text(json.dumps(d))
    assert Tokenizer.load(tmp_path / "v3.json").layout.name == "mid_block"


@pytest.mark.parametrize("layout", ALL)
@pytest.mark.parametrize("sparse", [True, False])
def test_simulator_reproduces_real_tokens(layout: str, sparse: bool) -> None:
    """Decoding the tokens of a real stream must rebuild the same top of book at every
    message end (prices are lossless near the touch; sizes are sampled)."""
    ev = random_stream(n_msgs=600, seed=4, sparse=sparse)
    r = replay(ev)
    f = r.frame
    cut = int(f["ts_ns"][f.height // 2])
    train = f.filter(pl.col("ts_ns") < cut)
    test = f.filter(pl.col("ts_ns") >= cut)
    tok = Tokenizer.fit(train, layout)
    sim = Simulator(tok, book_at(ev, cut), int(train["ts_ns"][-1]))
    tpe = tok.tokens_per_event
    for row in tok.encode(test, prev_ts=int(train["ts_ns"][-1])).reshape(-1, tpe):
        sim.step(row)
    # decoded timestamps are sampled from dt bins, so compare message by message: the
    # decoded stream's first state is its starting snapshot
    got = replay(sim.events()).states[1:]
    want = r.states.filter(pl.col("ts_ns") >= cut)
    assert sim.stats.unmatched == 0 and sim.stats.uncrossed == 0
    assert got.height == want.height
    assert got["best_bid"].to_list() == want["best_bid"].to_list()
    assert got["best_ask"].to_list() == want["best_ask"].to_list()


def test_activity_per_event_by_hand() -> None:
    from counterflow.tokenizer import activity_per_event

    # messages of 3, 1 and 2 events: none done yet -> 0; mean 3 -> round(4 log2 3) = 6;
    # mean of 3 and 1 = 2 -> 4
    got = activity_per_event(np.array([0, 0, 0, 5, 9, 9]))
    assert got.tolist() == [0, 0, 0, 6, 4, 4]


def test_touch_opp_counts_inside_offsets_from_the_opposite_best() -> None:
    from counterflow.book import ASK, BID
    from counterflow.tokenizer import LAYOUTS

    lay, dt = LAYOUTS["touch_opp"], LAYOUTS["touch_dt"]
    tick = 100
    d = np.arange(-300, 300, dtype=np.int64)
    for s in (1, 2, 5, 64, 65, 120, 400):
        bb, ba = 10_000_000, 10_000_000 + s * tick
        e = lay.remap(d, bb, ba, tick)  # type: ignore[attr-defined]
        assert (lay.remap(e, bb, ba, tick) == d).all()  # type: ignore[attr-defined]
        assert len(np.unique(e)) == len(d)
        for side in (BID, ASK):
            close = np.array([ba - tick if side == BID else bb + tick])  # closes the gap
            if s > 1:
                assert lay.price_offsets(close, side, bb, ba, tick).tolist() == [-1]
            assert (lay.price_of(lay.price_offsets(close, side, bb, ba, tick), side, bb, ba,
                                 tick) == close).all()
            out = np.array([bb - 3 * tick if side == BID else ba + 3 * tick])  # deeper
            assert (lay.price_offsets(out, side, bb, ba, tick)
                    == dt.price_offsets(out, side, bb, ba, tick)).all()


def test_touch_opp_changes_inside_tokens_of_the_synthetic_stream() -> None:
    """So the layout-parametrized round-trip and mask tests exercise the reflection."""
    f = replay(random_stream(n_msgs=300, seed=9)).frame
    a = Tokenizer.fit(f, "touch_dt").encode(f)
    b = Tokenizer.fit(f, "touch_opp").encode(f)
    assert (a != b).sum() > 10
