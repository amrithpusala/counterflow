from pathlib import Path

import polars as pl
import pytest
import zstandard

from counterflow.book import replay
from counterflow.data import drop_stale, find_gaps, load_events, split_by_minutes
from counterflow.io.segment import (
    FLAG_BATCH_START,
    FLAG_SNAPSHOT,
    SegmentKind,
    encode_event,
    write_segment,
)

S = 1_000_000_000  # ns
P0, TICK = 4_600_000_000_000, 1_000_000


def snap(t: int, recv: int = 0) -> list[bytes]:
    """A two-level book snapshot at exchange time t."""
    return [encode_event(3, "BTC-USD", 0, FLAG_SNAPSHOT | FLAG_BATCH_START, t, t + recv, P0,
                         10_000_000),
            encode_event(3, "BTC-USD", 1, FLAG_SNAPSHOT, t, t + recv, P0 + TICK, 10_000_000)]


def upd(t: int, side: int = 0, k: int = 1, size: int = 20_000_000, recv: int = 0) -> bytes:
    price = P0 - k * TICK if side == 0 else P0 + (k + 1) * TICK
    return encode_event(3, "BTC-USD", side, 0, t, t + recv, price, size)


def write(root: Path, hour: str, payloads: list[bytes], zst: bool = False) -> Path:
    d = root / "events" / "coinbase" / "BTC-USD" / "2026-12-21"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{hour}.seg"
    write_segment(p, SegmentKind.EVENTS, payloads)
    if zst:
        z = p.with_name(p.name + ".zst")
        z.write_bytes(zstandard.ZstdCompressor().compress(p.read_bytes()))
        p.unlink()
        return z
    return p


def updates(t0: int, t1: int, recv: int = 0) -> list[bytes]:
    return [upd(t * S // 10, side=t % 2, k=1 + t % 5, size=(1 + t % 7) * 1_000_000, recv=recv)
            for t in range(t0, t1)]


def test_one_directory_with_plain_and_compressed_hours(tmp_path: Path) -> None:
    write(tmp_path, "01", snap(0) + updates(1, 100))
    write(tmp_path, "02", updates(100, 200), zst=True)
    ev = load_events(tmp_path, "coinbase", "BTC-USD")
    assert ev.height == 2 + 199
    assert ev["exchange_ts_ns"].is_sorted()
    assert load_events([tmp_path], "coinbase", "BTC-USD").equals(ev)


def test_overlapping_recordings_merge_once(tmp_path: Path) -> None:
    a, b = tmp_path / "mac", tmp_path / "azure"
    write(a, "01", snap(0) + updates(1, 150))
    # a second recorder started later: its own snapshot, then the same exchange updates
    # (other receive times) through the end, and further on
    write(b, "01", snap(80 * S // 10, recv=7) + updates(80, 300, recv=7), zst=True)
    ev = load_events([a, b], "coinbase", "BTC-USD")
    upd_rows = ev.filter(pl.col("flags") & FLAG_SNAPSHOT == 0)
    assert upd_rows.height == 299  # updates 1..299, each once
    assert upd_rows["exchange_ts_ns"].n_unique() == 299
    assert ev["exchange_ts_ns"].is_sorted()
    assert ev.filter(pl.col("flags") & FLAG_SNAPSHOT != 0).height == 4  # both snapshots kept
    # the earlier recording's copy wins in the overlap
    ov = upd_rows.filter(pl.col("exchange_ts_ns").is_between(80 * S // 10, 149 * S // 10))
    assert (ov["recv_ts_ns"] == ov["exchange_ts_ns"]).all()
    # order of directories does not change the replayed stream
    assert load_events([b, a], "coinbase", "BTC-USD").equals(ev)
    assert replay(ev).frame.height == 299


def test_repeats_inside_one_recording_are_kept(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    same = [upd(5 * S, size=3_000_000), upd(5 * S, size=4_000_000), upd(5 * S, size=3_000_000)]
    write(a, "01", snap(0) + same)
    write(b, "01", snap(0) + same[:1])
    ev = load_events([a, b], "coinbase", "BTC-USD")
    got = ev.filter(pl.col("exchange_ts_ns") == 5 * S)["size"].to_list()
    assert got == [3_000_000, 4_000_000, 3_000_000]


def test_gap_drops_stale_events_until_the_next_snapshot(tmp_path: Path) -> None:
    write(tmp_path, "01", snap(0) + updates(1, 100)  # 0.1 .. 9.9 s
          + [upd(200 * S), upd(201 * S, k=2)]  # after a 190 s gap: stale book
          + snap(202 * S) + [upd(203 * S, k=3)])
    ev = load_events(tmp_path, "coinbase", "BTC-USD")
    ts = ev["exchange_ts_ns"].to_list()
    assert 200 * S not in ts and 201 * S not in ts
    assert ts[-3:] == [202 * S, 202 * S, 203 * S]
    assert find_gaps(ev) == [(99 * S // 10, 202 * S)]
    assert drop_stale(ev).equals(ev)
    t0 = S // 10  # first replayed event
    gap_min = (202 * S - t0) / 60e9
    split_by_minutes(ev, {"train": (0, 4), "test": (gap_min + 0.001, 4)})
    with pytest.raises(ValueError, match="spans a 192 s gap"):
        split_by_minutes(ev, {"train": (0, 0.1), "test": (0.1, 4)})


def test_seg_and_zst_of_the_same_hour_is_an_error(tmp_path: Path) -> None:
    p = write(tmp_path, "01", snap(0) + updates(1, 10))
    p.with_name("01.seg.zst").write_bytes(zstandard.ZstdCompressor().compress(p.read_bytes()))
    with pytest.raises(ValueError, match=r"both \.seg and \.seg\.zst"):
        load_events(tmp_path, "coinbase", "BTC-USD")
