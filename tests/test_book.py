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
    r = replay(ev)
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
