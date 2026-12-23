"""CI gate: fail if a committed report's fidelity metrics regress past the baseline.

uv run python scripts/check_fidelity.py            # check reports/ against the baseline
uv run python scripts/check_fidelity.py --update   # re-baseline after an intended change

Rules and tolerances: counterflow.fidelity. Exit code 1 on any regression.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from counterflow.fidelity import check, load_reports, make_baseline


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--baseline", type=Path, default=Path("reports/fidelity_baseline.json"))
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args()
    current = {k: v for k, v in load_reports(args.reports).items() if "rows" in v}
    if args.update:
        old = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
        b = make_baseline(current, old.get("tolerance"))
        args.baseline.write_text(json.dumps(b, indent=2, sort_keys=True) + "\n")
        print(f"baseline: {len(b['reports'])} reports -> {args.baseline}")
        return 0
    if not args.baseline.exists():
        print(f"no baseline at {args.baseline}; create one with --update", file=sys.stderr)
        return 1
    r = check(json.loads(args.baseline.read_text()), current)
    for u in r.unbaselined:
        print(f"note: {u} has no baseline (add it with --update)")
    for f in r.failures:
        print(f"REGRESSION {f}")
    print(f"{r.checked} values checked, {len(r.failures)} regressions")
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
