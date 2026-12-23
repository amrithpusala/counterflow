import polars as pl
from synth import LOT, TICK, make_events, random_stream

from counterflow.book import ASK, BID, Book, EventType, book_at, replay


def test_event_types_from_absolute_sizes() -> None:
    b = Book()
    assert b.apply(BID, 100, 5) == (EventType.ADD, 5)
    assert b.apply(BID, 100, 8) == (EventType.INC, 3)
    assert b.apply(BID, 100, 2) == (EventType.DEC, -6)
    assert b.apply(BID, 100, 2) == (EventType.NOOP, 0)
    assert b.apply(BID, 100, 0) == (EventType.DEL, -2)
    assert b.apply(BID, 100, 0) == (EventType.NOOP, 0)


def test_best_prices_and_nearest() -> None:
    b = Book()
    for p in (90, 95, 99):
        b.apply(BID, p, 1)
    for p in (101, 140):
        b.apply(ASK, p, 1)
    assert (b.best_bid(), b.best_ask(), b.spread(), b.mid2()) == (99, 101, 2, 200)
    assert b.nearest(BID, 96) == 95
    assert b.nearest(BID, 97) == 99  # tie between 95 and 99 goes to the better bid
    assert b.nearest(ASK, 120) == 101
    assert b.nearest(ASK, 121) == 140


def test_uncross_removes_levels_through_the_price() -> None:
    b = Book()
    for p in (101, 102, 103):
        b.apply(ASK, p, 1)
    b.apply(BID, 102, 1)
    assert b.uncross(BID, 102) == [101, 102]
    assert b.best_ask() == 103


def test_replay_reference_is_previous_group() -> None:
    t0, t1, t2 = 10, 20, 30
    ev = make_events([
        (BID, 5, 99 * TICK, LOT, t0), (ASK, 1, 101 * TICK, LOT, t0),  # snapshot
        (BID, 0, 100 * TICK, LOT, t1),  # improves the bid
        (ASK, 0, 101 * TICK, 0, t1),  # removes the ask (book one-sided mid-message)
        (ASK, 0, 102 * TICK, LOT, t1),
        (BID, 0, 100 * TICK, 2 * LOT, t2),
    ])
    r = replay(ev, canonical=False)
    f = r.frame
    assert f["type"].to_list() == [EventType.ADD, EventType.DEL, EventType.ADD, EventType.INC]
    # events of the t1 message are measured against the snapshot book (99/101)
    assert f["mid2"].to_list()[:3] == [200 * TICK] * 3
    # the t2 event is measured against the book after message t1 (100/102)
    assert f["mid2"].to_list()[3] == 202 * TICK
    assert r.states["best_bid"].to_list() == [99 * TICK, 100 * TICK, 100 * TICK]
    assert r.crossed_states == 0 and r.snapshot_count == 2


def test_snapshot_resets_book() -> None:
    ev = make_events([
        (BID, 5, 99 * TICK, LOT, 1), (ASK, 1, 101 * TICK, LOT, 1),
        (BID, 0, 98 * TICK, LOT, 2),
        (BID, 5, 50 * TICK, LOT, 3), (ASK, 1, 51 * TICK, LOT, 3),  # resync snapshot
    ])
    b = book_at(ev, 4)
    assert list(b.sides[BID]) == [50 * TICK] and list(b.sides[ASK]) == [51 * TICK]


def test_random_stream_replays_cleanly() -> None:
    r = replay(random_stream(seed=3))
    assert r.crossed_states == 0
    assert r.frame.height > 1000
    assert set(r.frame["type"].unique().to_list()) <= {0, 1, 2, 3}


def test_canonical_order_puts_removals_first_and_keeps_message_ends() -> None:
    """A bid ADD that crosses an ask removed later in the same message is moved after the
    removal; the book at each message end does not change."""
    t0, t1, t2 = 10, 20, 30
    ev = make_events([
        (BID, 5, 99 * TICK, LOT, t0), (ASK, 1, 101 * TICK, LOT, t0), (ASK, 1, 103 * TICK, LOT, t0),
        (BID, 0, 101 * TICK, LOT, t1),  # crosses the 101 ask in feed order...
        (BID, 0, 99 * TICK, 3 * LOT, t1),  # INC
        (ASK, 0, 101 * TICK, 0, t1),  # ...which this removes
        (ASK, 0, 103 * TICK, LOT // 2, t2),  # DEC
        (ASK, 0, 102 * TICK, LOT, t2),  # ADD, stays after
    ])
    raw, can = replay(ev, canonical=False), replay(ev)
    assert can.frame["type"].to_list() == [EventType.DEL, EventType.INC, EventType.ADD,
                                           EventType.DEC, EventType.ADD]
    assert can.states.equals(raw.states) and can.canonical_violations == 0
    assert can.frame.sort("ts_ns", "side", "price").equals(raw.frame.sort("ts_ns", "side",
                                                                           "price"))


def test_canonical_order_keeps_feed_order_when_a_price_repeats() -> None:
    ev = make_events([
        (BID, 5, 99 * TICK, LOT, 10), (ASK, 1, 101 * TICK, LOT, 10),
        (BID, 0, 100 * TICK, LOT, 20), (BID, 0, 100 * TICK, 0, 20),  # ADD then DEL, same price
    ])
    r = replay(ev)
    assert r.frame["type"].to_list() == [EventType.ADD, EventType.DEL]
    assert r.canonical_violations == 1


def test_canonical_order_never_crosses_the_live_book() -> None:
    """In canonical order, applying events one at a time never crosses the book (given the
    message ends are uncrossed and no price repeats within a message)."""
    ev = random_stream(n_msgs=500, seed=21)
    r = replay(ev)
    bad = set(r.frame.with_columns(g=pl.col("ts_ns")).group_by("g", "side", "price").len()
              .filter(pl.col("len") > 1)["g"].to_list())
    b = book_at(ev, int(r.frame["ts_ns"][0]))
    crossings = 0
    for ts, side, price, size in r.frame.select("ts_ns", "side", "price", "size").iter_rows():
        b.apply(side, price, size)
        bb, ba = b.best_bid(), b.best_ask()
        if ts not in bad and bb is not None and ba is not None and bb >= ba:
            crossings += 1
    assert crossings == 0


def test_book_arrays_track_every_change() -> None:
    """The numpy mirror equals the sorted levels after any mix of ADD/INC/DEC/DEL, uncross
    and clear."""
    import numpy as np

    from counterflow.book import ASK, BID, Book

    rng = np.random.default_rng(0)
    b = Book()
    for s in (BID, ASK):
        b.arrays(s)  # build early, so every later change goes through the mirror
    for i in range(3000):
        side = int(rng.integers(2))
        price = int(rng.integers(90, 110)) + (0 if side == BID else 15)
        b.apply(side, price, int(rng.integers(0, 4)))
        if i == 1500:
            b.uncross(BID, 112)
        if i == 2500:
            b.clear()
        for s in (BID, ASK):
            keys, sizes = b.arrays(s)
            assert keys.tolist() == list(b.sides[s].keys())
            assert sizes.tolist() == list(b.sides[s].values())
