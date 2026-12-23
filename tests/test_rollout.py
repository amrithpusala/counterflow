import numpy as np
import pytest
from synth import TICK
from tiny import tiny

from counterflow.book import ASK, BID, Book, replay
from counterflow.paths import book_path, grid, paired_impact
from counterflow.rollout import Order, order_events, rollout, snapshot_prompt

SEC = 10**9


def _book(bids: dict[int, int], asks: dict[int, int]) -> Book:
    b = Book()
    for p, s in bids.items():
        b.apply(BID, p, s)
    for p, s in asks.items():
        b.apply(ASK, p, s)
    return b


def test_order_walks_levels_in_canonical_order() -> None:
    b = _book({99: 5}, {100: 3, 101: 4, 103: 10})
    evs, fill = order_events(b, Order(BID, 9, 0, price=102))
    assert evs == [(ASK, 100, 0), (ASK, 101, 0), (BID, 102, 2)]
    assert (fill.filled, fill.levels_hit, fill.rested) == (7, 2, 2)
    assert fill.notional == 100 * 3 + 101 * 4
    assert b.best_ask() == 100  # the book itself is untouched


def test_market_sell_partial_fill_never_rests() -> None:
    b = _book({99: 5, 98: 5}, {100: 3})
    evs, fill = order_events(b, Order(ASK, 7, 0))
    assert evs == [(BID, 99, 0), (BID, 98, 3)]
    assert (fill.filled, fill.rested, fill.avg_price()) == (7, 0, (99 * 5 + 98 * 2) // 7)


def test_passive_limit_only_rests() -> None:
    b = _book({99: 5}, {100: 3})
    evs, fill = order_events(b, Order(BID, 4, 0, price=99))
    assert evs == [(BID, 99, 9)] and fill.filled == 0 and fill.rested == 4


def test_order_rejects_nonpositive_size() -> None:
    with pytest.raises(ValueError):
        order_events(_book({99: 1}, {100: 1}), Order(BID, 0, 0))


@pytest.mark.parametrize("mask", ["none", "levels", "full"])
def test_rollout_reaches_horizon_and_is_deterministic(mask: str) -> None:
    t = tiny()
    a = rollout(t.model, t.tok, t.prompt, t.book, t.start_ts, SEC, 3, seed=2, mask=mask)
    b = rollout(t.model, t.tok, t.prompt, t.book, t.start_ts, SEC, 3, seed=2, mask=mask)
    assert not a.truncated
    assert [s.tokens for s in a.base] == [s.tokens for s in b.base]
    assert all(s.sim.ts >= t.start_ts + SEC for s in a.base)
    assert all(o is None for o in a.order)


def test_full_mask_streams_are_valid() -> None:
    t = tiny()
    r = rollout(t.model, t.tok, t.prompt, t.book, t.start_ts, 2 * SEC, 4, seed=0, mask="full")
    for s in r.base:
        assert s.stats.invalid() == 0
        assert replay(s.sim.events()).crossed_states == 0
        assert s.constraint is not None and s.constraint.constrained_events > 0


def test_base_arm_is_unchanged_by_the_order() -> None:
    """Forks and finished rows leave the batch without reseeding the other streams."""
    t = tiny()
    plain = rollout(t.model, t.tok, t.prompt, t.book, t.start_ts, 2 * SEC, 3, seed=1)
    o = Order(BID, 5 * 10**7, t.start_ts + SEC // 2)
    r = rollout(t.model, t.tok, t.prompt, t.book, t.start_ts, 2 * SEC, 3, seed=1, order=o)
    assert [s.tokens for s in r.base] == [s.tokens for s in plain.base]
    tpe = t.tok.tokens_per_event
    for b, f in zip(r.base, r.order, strict=True):
        assert f is not None and f.fill is not None
        assert f.fill.ts_ns >= o.ts_ns
        n = f.fork_at
        assert n is not None and n % tpe == 0
        assert f.tokens[:n] == b.tokens[:n]  # shared history
        assert f.tokens[n : n + f.fill.tokens] != b.tokens[n : n + f.fill.tokens]
        assert f.fill.tokens % tpe == 0 and f.fill.tokens > 0


def test_order_applies_exactly_and_paths_diverge_after_it() -> None:
    t = tiny()
    ba = t.book.best_ask()
    assert ba is not None
    o = Order(BID, 1, t.start_ts, price=ba + 1000 * TICK)  # tiny: fills at the best ask
    r = rollout(t.model, t.tok, t.prompt, t.book, t.start_ts, SEC, 2, seed=3, order=o)
    g = grid(t.start_ts, t.start_ts + SEC, 10**8)
    for b, f in zip(r.base, r.order, strict=True):
        assert f is not None and f.fill is not None
        assert f.fill.filled == 1 and f.fill.avg_price() == ba and f.fill.rested == 0
        ev = f.sim.events()
        assert ((ev["price"] == ba) & (ev["exchange_ts_ns"] == f.fill.ts_ns)).any()
        pb, pf = book_path(b.sim.events(), g), book_path(f.sim.events(), g)
        assert pb.mid2[0] == pf.mid2[0] == t.book.best_bid() + ba  # type: ignore[operator]


def test_paired_impact_signs_by_direction() -> None:
    g = np.array([0, 1])
    from counterflow.paths import BookPath
    base = [BookPath(g, np.array([200, 200]), np.array([2, 2]))]
    up = [BookPath(g, np.array([200, 204]), np.array([2, 2]))]
    assert paired_impact(base, up, +1, 1).ticks[0].tolist() == [0.0, 2.0]
    assert paired_impact(base, up, -1, 1).ticks[0].tolist() == [0.0, -2.0]
    assert np.isclose(paired_impact(base, up, +1, 1).bp[0, 1], 2 / 100 * 1e4)


def test_order_time_outside_horizon_is_rejected() -> None:
    t = tiny()
    with pytest.raises(ValueError):
        rollout(t.model, t.tok, t.prompt, t.book, t.start_ts, SEC, 1, 0,
                order=Order(BID, 1, t.start_ts + SEC))


def test_snapshot_prompt_is_event_aligned_and_usable() -> None:
    t = tiny()
    p = snapshot_prompt(t.tok, t.book, t.start_ts, max_events=t.model.c.ctx // 5)
    assert len(p) == t.model.c.ctx and len(p) % t.tok.tokens_per_event == 0
    r = rollout(t.model, t.tok, p, t.book, t.start_ts, SEC // 2, 1, seed=0)
    assert r.base[0].stats.invalid() == 0
