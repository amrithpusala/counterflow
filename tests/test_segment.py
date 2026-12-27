from pathlib import Path

import pytest

from counterflow.io.segment import (
    FLAG_BATCH_END,
    FLAG_BATCH_START,
    FLAG_SNAPSHOT,
    DecodeError,
    SegmentError,
    SegmentKind,
    decode_event,
    encode_event,
    inspect,
    read_events,
    scan_segment,
    write_segment,
)


def ev(i: int, **kw: int) -> bytes:
    args = {"exchange": 3, "symbol": "BTC-USD", "side": i % 2, "flags": 0,
            "exchange_ts_ns": 1_000 + i, "recv_ts_ns": 2_000_000_000 + i * 1_000_000,
            "price": 4_600_000_000_000 + i * 1_000_000, "size": 21_968 * (i + 1)}
    args.update(kw)
    return encode_event(**args)  # type: ignore[arg-type]


def test_roundtrip_all_seq_variants(tmp_path: Path) -> None:
    payloads = [ev(0, flags=FLAG_SNAPSHOT | FLAG_BATCH_START), ev(1, seq_tag=1, seq_a=0xDEADBEEF),
                ev(2, seq_tag=2, seq_a=42), ev(3, seq_tag=3, seq_a=-5, seq_b=7,
                                               flags=FLAG_BATCH_END)]
    p = tmp_path / "01.seg"
    write_segment(p, SegmentKind.EVENTS, payloads)
    df = read_events(p)
    assert df.height == 4
    assert df["price"].to_list() == [4_600_000_000_000 + i * 1_000_000 for i in range(4)]
    assert df["seq_a"].to_list() == [0, 0xDEADBEEF, 42, -5]
    assert df["seq_b"].to_list() == [0, 0, 0, 7]
    assert df["flags"].to_list() == [5, 0, 0, 2]
    assert df["price"].dtype.is_integer()  # fixed-point stays integer


def test_torn_tail_is_detected_and_skipped(tmp_path: Path) -> None:
    p = tmp_path / "01.seg"
    write_segment(p, SegmentKind.EVENTS, [ev(0), ev(1), ev(2)])
    full = p.read_bytes()
    p.write_bytes(full[:-5])  # cut into the last record
    scan = scan_segment(p)
    assert scan.torn and len(scan.records) == 2
    with pytest.raises(SegmentError):
        read_events(p)
    assert read_events(p, strict=False).height == 2
    line = inspect(p)
    assert not line.ok and line.records == 2 and line.items == 2


def test_bad_crc_stops_the_scan(tmp_path: Path) -> None:
    p = tmp_path / "01.seg"
    write_segment(p, SegmentKind.EVENTS, [ev(0), ev(1)])
    b = bytearray(p.read_bytes())
    b[16 + 8 + 3] ^= 0xFF  # flip a payload byte of the first record
    p.write_bytes(bytes(b))
    scan = scan_segment(p)
    assert scan.torn and len(scan.records) == 0


def test_bad_header(tmp_path: Path) -> None:
    p = tmp_path / "x.seg"
    p.write_bytes(b"NOTASEG\x00" + bytes(8))
    with pytest.raises(SegmentError):
        scan_segment(p)
    p.write_bytes(b"TVSEG\x00\x00\x01" + bytes([9]) + bytes(7))
    with pytest.raises(SegmentError):
        scan_segment(p)


def test_empty_segment(tmp_path: Path) -> None:
    p = tmp_path / "01.seg"
    write_segment(p, SegmentKind.EVENTS, [])
    assert read_events(p).height == 0
    assert inspect(p).ok


@pytest.mark.parametrize("mutate,err", [
    (lambda b: bytes([2]) + b[1:], "version"),
    (lambda b: b[:1] + bytes([9]) + b[2:], "exchange"),
    (lambda b: b[:2] + bytes([2]) + b[3:], "side"),
    (lambda b: b[:3] + bytes([0x80]) + b[4:], "flags"),
    (lambda b: b[:-1] + bytes([7]), "seq_tag"),
    (lambda b: b + b"\x00", "trailing"),
    (lambda b: b[:20], "truncated"),
])
def test_decode_rejects_malformed(mutate, err) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(DecodeError, match=err):
        decode_event(mutate(ev(0)))


def test_inspect_span_uses_recv_time(tmp_path: Path) -> None:
    p = tmp_path / "01.seg"
    write_segment(p, SegmentKind.EVENTS, [ev(i) for i in range(11)])
    line = inspect(p)
    assert line.ok and line.items == 11
    assert line.span_s == pytest.approx(0.010)


def _zst_fixture(tmp_path: Path, n: int = 50) -> tuple[Path, Path]:
    import zstandard

    raw = tmp_path / "07.seg"
    write_segment(raw, SegmentKind.EVENTS, [ev(i) for i in range(n)])
    zst = tmp_path / "07.seg.zst"
    zst.write_bytes(zstandard.ZstdCompressor(level=9).compress(raw.read_bytes()))
    return raw, zst


def test_zst_segment_reads_like_the_raw_segment(tmp_path: Path) -> None:
    raw, zst = _zst_fixture(tmp_path)
    assert read_events(zst).equals(read_events(raw))
    a, b = inspect(raw), inspect(zst)
    assert (a.ok, a.records, a.items, a.span_s, a.valid_bytes) == (
        b.ok, b.records, b.items, b.span_s, b.valid_bytes)


def test_zst_with_several_frames(tmp_path: Path) -> None:
    import zstandard

    raw, zst = _zst_fixture(tmp_path)
    data = raw.read_bytes()
    c = zstandard.ZstdCompressor()
    cut = len(data) // 3
    zst.write_bytes(c.compress(data[:cut]) + c.compress(data[cut:]))
    assert read_events(zst).equals(read_events(raw))


def test_zst_truncated_or_corrupt_fails_loudly(tmp_path: Path) -> None:
    _, zst = _zst_fixture(tmp_path, n=2000)
    good = zst.read_bytes()
    zst.write_bytes(good[: len(good) // 2])
    with pytest.raises(SegmentError, match="truncated"):
        read_events(zst)
    zst.write_bytes(b"")
    with pytest.raises(SegmentError, match="truncated"):
        scan_segment(zst)
    bad = bytearray(good)
    bad[len(bad) // 2] ^= 0xFF
    zst.write_bytes(bytes(bad))
    with pytest.raises(SegmentError):
        read_events(zst)


def test_zst_of_a_non_segment_is_bad_magic(tmp_path: Path) -> None:
    import zstandard

    p = tmp_path / "x.seg.zst"
    p.write_bytes(zstandard.ZstdCompressor().compress(b"not a segment at all"))
    with pytest.raises(SegmentError, match="bad magic"):
        scan_segment(p)
