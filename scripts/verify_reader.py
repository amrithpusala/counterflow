"""Check counterflow's segment reader against tv-inspect, segment by segment.

Usage: uv run python scripts/verify_reader.py DATA_DIR [--tv-inspect PATH]
Exit 1 on any mismatch.

tv-inspect reads only plain .seg files. Each .seg.zst under DATA_DIR is decompressed into a
temporary directory (never into DATA_DIR) for tv-inspect, and compared with counterflow
reading the .zst directly.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from counterflow.io.segment import inspect, read_segment_bytes

LINE = re.compile(
    r"^(ok|BAD)\s+(\S+)\s+(events|raw) records=(\d+) (?:events|frames)=(\d+) span_s=([\d.]+)"
)
DEFAULT_TV = Path.home() / "tickvault/build/release/apps/tv-recorder/tv-inspect"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--tv-inspect", type=Path, default=DEFAULT_TV)
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="verify-zst-") as tmp:
        ours = {}  # tv-inspect path -> the file counterflow reads
        for z in sorted(data_dir.rglob("*.seg.zst")):
            plain = Path(tmp, z.relative_to(data_dir).with_suffix(""))
            plain.parent.mkdir(parents=True, exist_ok=True)
            plain.write_bytes(read_segment_bytes(z))
            ours[plain.resolve()] = z
        targets = [str(data_dir)] + ([tmp] if ours else [])
        proc = subprocess.run([str(args.tv_inspect), *targets], capture_output=True, text=True,
                              check=False)
    ref = {}
    for line in proc.stdout.splitlines():
        m = LINE.match(line)
        if m:
            p = Path(m[2]).resolve()
            ref[ours.get(p, p)] = (m[1] == "ok", int(m[4]), int(m[5]), float(m[6]))
    total_bytes = re.search(r"bytes=(\d+)", proc.stdout)
    mismatches = 0
    our_bytes = 0
    for path, (ok, records, items, span) in sorted(ref.items()):
        got = inspect(path)
        our_bytes += got.valid_bytes
        problems = []
        if got.ok != ok:
            problems.append(f"ok {got.ok} vs {ok}")
        if got.records != records:
            problems.append(f"records {got.records} vs {records}")
        if got.items is not None and got.items != items:
            problems.append(f"events {got.items} vs {items}")
        if got.span_s is not None and abs(got.span_s - span) > 1e-5:
            problems.append(f"span_s {got.span_s:.6f} vs {span:.6f}")
        status = "MATCH" if not problems else "MISMATCH " + "; ".join(problems)
        mismatches += bool(problems)
        print(f"{status:8s} {path.relative_to(data_dir)} records={got.records}"
              + (f" events={got.items}" if got.items is not None else ""))
    if total_bytes and int(total_bytes[1]) != our_bytes:
        print(f"MISMATCH total bytes {our_bytes} vs {total_bytes[1]}")
        mismatches += 1
    print(f"segments={len(ref)} mismatches={mismatches} bytes={our_bytes}")
    return 1 if mismatches or not ref else 0


if __name__ == "__main__":
    sys.exit(main())
