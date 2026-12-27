"""Reader for TickVault segment files.

Mirrors ~/tickvault/apps/tv-recorder/include/tv/recorder/segment.hpp and
libs/tv-core/include/tv/core/codec.hpp (codec v1):

    header : 8-byte magic b"TVSEG\\0\\0\\1", u8 kind, 7 zero bytes
    record : [u32 len LE][u32 crc32c(payload) LE][payload]
    event  : u8 version | u8 exchange | u8 side | u8 flags | u8 symbol_len | symbol
             i64 exchange_ts_ns | i64 recv_ts_ns | i64 price | i64 size
             u8 seq_tag | seq payload (0 none, 1 u32 crc, 2 u64 counter, 3 i64 prev + i64 cur)

A `<HH>.seg.zst` file (TickVault's retention compresses sealed hourly segments whole) is
decompressed in memory first; a truncated or corrupt compressed file raises SegmentError
rather than reading as a torn segment, since retention only keeps a .zst that decompresses
byte-identical to its .seg.

Prices and sizes stay int64 fixed-point mantissas at 1e-8 (tv::kScale); never floats.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

import crc32c
import numpy as np
import polars as pl
import zstandard

MAGIC = b"TVSEG\x00\x00\x01"
HEADER_SIZE = 16
RECORD_HEADER_SIZE = 8
MAX_RECORD_LEN = 64 * 1024 * 1024
CODEC_VERSION = 1
SCALE = 100_000_000  # fixed-point scale, 8 decimals

FLAG_SNAPSHOT = 1 << 0
FLAG_BATCH_END = 1 << 1
FLAG_BATCH_START = 1 << 2
FLAGS_ALL = 0b111

_REC_HDR = struct.Struct("<II")
_FIXED = struct.Struct("<qqqq")
_SEQ_SIZES = {0: 0, 1: 4, 2: 8, 3: 16}


class SegmentKind(IntEnum):
    RAW = 1
    EVENTS = 2


class Exchange(IntEnum):
    KRAKEN = 1
    OKX = 2
    COINBASE = 3


class SegmentError(Exception):
    """The file is not a valid segment (bad header)."""


class DecodeError(Exception):
    """A record payload is not a valid codec v1 BookEvent."""


@dataclass
class Scan:
    """Framing-level result of reading one segment, like tv::read_segment."""

    path: Path
    kind: SegmentKind
    records: list[memoryview] = field(default_factory=list)
    valid_bytes: int = HEADER_SIZE
    torn: bool = False  # trailing bytes that do not form an intact record


ZST_CHUNK = 1 << 20


def read_segment_bytes(path: str | Path) -> bytes:
    """The bytes of a segment file, decompressing `.zst` (one or more zstd frames)."""
    p = Path(path)
    if p.suffix != ".zst":
        return p.read_bytes()
    out: list[bytes] = []
    dctx = zstandard.ZstdDecompressor()
    frames, open_frame = 0, False
    try:
        with open(p, "rb") as fh:
            dobj = dctx.decompressobj()
            while chunk := fh.read(ZST_CHUNK):
                while chunk:
                    out.append(dobj.decompress(chunk))
                    open_frame = True
                    chunk = b""
                    if dobj.eof:  # a frame ended; the rest of the chunk starts the next one
                        frames, open_frame = frames + 1, False
                        chunk = dobj.unused_data
                        dobj = dctx.decompressobj()
    except zstandard.ZstdError as e:
        raise SegmentError(f"{p}: corrupt zstd data ({e})") from e
    if frames == 0 or open_frame:
        raise SegmentError(f"{p}: truncated zstd data")
    return b"".join(out)


def scan_segment(path: str | Path) -> Scan:
    """Read the header and every intact record. Stops at the first torn/corrupt record."""
    p = Path(path)
    data = memoryview(read_segment_bytes(p))
    if len(data) < HEADER_SIZE or bytes(data[:8]) != MAGIC:
        raise SegmentError(f"{p}: bad magic")
    kind_byte = data[8]
    if kind_byte not in (1, 2) or any(data[9:16]):
        raise SegmentError(f"{p}: bad header kind/reserved bytes")
    scan = Scan(path=p, kind=SegmentKind(kind_byte))
    off = HEADER_SIZE
    n = len(data)
    while off < n:
        if n - off < RECORD_HEADER_SIZE:
            scan.torn = True
            break
        length, crc = _REC_HDR.unpack_from(data, off)
        end = off + RECORD_HEADER_SIZE + length
        if length > MAX_RECORD_LEN or end > n:
            scan.torn = True
            break
        payload = data[off + RECORD_HEADER_SIZE : end]
        if crc32c.crc32c(payload) != crc:
            scan.torn = True
            break
        scan.records.append(payload)
        off = end
    scan.valid_bytes = off
    return scan


EVENT_SCHEMA = {
    "exchange": pl.UInt8,
    "symbol": pl.Utf8,
    "side": pl.UInt8,  # 0 bid, 1 ask
    "flags": pl.UInt8,
    "exchange_ts_ns": pl.Int64,
    "recv_ts_ns": pl.Int64,
    "price": pl.Int64,  # fixed-point, 1e-8
    "size": pl.Int64,  # fixed-point, 1e-8; absolute resting size, 0 deletes the level
    "seq_tag": pl.UInt8,
    "seq_a": pl.Int64,  # crc / counter / prev (0 if none)
    "seq_b": pl.Int64,  # cur for linked seq (0 otherwise)
}


EventTuple = tuple[int, str, int, int, int, int, int, int, int, int, int]


def decode_event(buf: memoryview | bytes) -> EventTuple:
    """Decode exactly one event occupying all of `buf`. Raises DecodeError."""
    n = len(buf)
    if n < 5:
        raise DecodeError("truncated")
    version, exchange, side, flags, slen = buf[0], buf[1], buf[2], buf[3], buf[4]
    if version != CODEC_VERSION:
        raise DecodeError("version")
    if exchange not in (1, 2, 3):
        raise DecodeError("exchange")
    if side > 1:
        raise DecodeError("side")
    if flags & ~FLAGS_ALL:
        raise DecodeError("flags")
    if slen == 0 or slen > 16:
        raise DecodeError("symbol")
    off = 5 + slen
    if n < off + 33:
        raise DecodeError("truncated")
    symbol = bytes(buf[5:off]).decode("ascii")
    ets, rts, price, size = _FIXED.unpack_from(buf, off)
    off += 32
    tag = buf[off]
    off += 1
    if tag not in _SEQ_SIZES:
        raise DecodeError("seq_tag")
    need = _SEQ_SIZES[tag]
    if n < off + need:
        raise DecodeError("truncated")
    if n > off + need:
        raise DecodeError("trailing")
    a = b = 0
    if tag == 1:
        (a,) = struct.unpack_from("<I", buf, off)
    elif tag == 2:
        (a,) = struct.unpack_from("<Q", buf, off)
        a = int(np.int64(np.uint64(a)))  # counters never exceed 2^63 in practice
    elif tag == 3:
        a, b = struct.unpack_from("<qq", buf, off)
    return exchange, symbol, side, flags, ets, rts, price, size, tag, a, b


def read_events(path: str | Path, *, strict: bool = True) -> pl.DataFrame:
    """Decode every event of an events segment into a Polars frame (file order).

    strict: raise on a torn tail or decode error instead of skipping.
    """
    scan = scan_segment(path)
    if scan.kind != SegmentKind.EVENTS:
        raise SegmentError(f"{path}: not an events segment")
    if strict and scan.torn:
        raise SegmentError(f"{path}: torn tail at byte {scan.valid_bytes}")
    rows: list[EventTuple] = []
    for rec in scan.records:
        try:
            rows.append(decode_event(rec))
        except DecodeError:
            if strict:
                raise
    return pl.DataFrame(rows, schema=EVENT_SCHEMA, orient="row")


@dataclass
class InspectLine:
    """What tv-inspect prints for one segment (events only for `items`/`span_s`)."""

    path: Path
    kind: SegmentKind
    ok: bool
    records: int
    items: int | None  # events decoded (None for raw: needs zstd block decoding)
    span_s: float | None
    valid_bytes: int


def inspect(path: str | Path) -> InspectLine:
    scan = scan_segment(path)
    if scan.kind == SegmentKind.RAW:
        return InspectLine(scan.path, scan.kind, not scan.torn, len(scan.records), None, None,
                           scan.valid_bytes)
    errors = 0
    first, last = None, None
    items = 0
    for rec in scan.records:
        try:
            ev = decode_event(rec)
        except DecodeError:
            errors += 1
            continue
        items += 1
        rts = ev[5]
        first = rts if first is None else min(first, rts)
        last = rts if last is None else max(last, rts)
    span = (last - first) / 1e9 if items and first is not None and last is not None else 0.0
    return InspectLine(scan.path, scan.kind, not scan.torn and errors == 0, len(scan.records),
                       items, span, scan.valid_bytes)


def encode_event(exchange: int, symbol: str, side: int, flags: int, exchange_ts_ns: int,
                 recv_ts_ns: int, price: int, size: int, seq_tag: int = 0, seq_a: int = 0,
                 seq_b: int = 0) -> bytes:
    """Codec v1 encoding of one event (the inverse of decode_event). Used by tests and
    fixtures; Counterflow never writes into TickVault's data."""
    sym = symbol.encode("ascii")
    out = bytes([CODEC_VERSION, exchange, side, flags, len(sym)]) + sym
    out += _FIXED.pack(exchange_ts_ns, recv_ts_ns, price, size) + bytes([seq_tag])
    if seq_tag == 1:
        out += struct.pack("<I", seq_a)
    elif seq_tag == 2:
        out += struct.pack("<Q", seq_a)
    elif seq_tag == 3:
        out += struct.pack("<qq", seq_a, seq_b)
    return out


def write_segment(path: str | Path, kind: SegmentKind, payloads: list[bytes]) -> None:
    """Write a segment file: header, then one framed record per payload."""
    with open(path, "wb") as fh:
        fh.write(MAGIC + bytes([int(kind)]) + bytes(7))
        for p in payloads:
            fh.write(_REC_HDR.pack(len(p), crc32c.crc32c(p)) + p)
