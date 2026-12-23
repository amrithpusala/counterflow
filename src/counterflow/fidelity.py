"""Fidelity gate: fail CI if a committed report's metrics regress past the baseline.

`reports/fidelity_baseline.json` records, for each committed `results.json`, the evaluation
window and every row's mean (over streams) KS, W1/std and ACF gap per metric, plus the mean
`invalid` decoder count. `check` compares the committed reports with it:

- KS, ACF gap: fail if current > baseline + max(ks_abs, floor_mult * the report's noise floor)
- W1/std:      fail if current > baseline * (1 + w1_rel) + floor_mult * noise floor
- invalid:     fail if current > baseline * (1 + invalid_rel) (so a 0 must stay 0)
- a baselined report, row or metric that disappears, turns NaN, or whose window changed

The noise floor is the report's own real-vs-real row: two real windows differ by about that
much, so a change smaller than a couple of floors is noise, not a regression. Improvements
never fail. After an intended change, re-baseline with `scripts/check_fidelity.py --update`
and commit the new baseline with the report, so the diff shows what moved.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

METRICS = ("spread", "returns", "inter_arrival", "order_size", "vol_clustering")
DEFAULT_TOLERANCE = {"ks_abs": 0.02, "w1_rel": 0.10, "floor_mult": 2.0, "invalid_rel": 0.10}


def _mean(xs: list[float]) -> float:
    a = np.array([np.nan if x is None else x for x in xs], dtype=np.float64)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def summarize(results: dict) -> dict:
    """The baseline entry of one results.json."""
    rows = {}
    for name, streams in results["rows"].items():
        r: dict[str, float] = {}
        for m in METRICS:
            if all(m in s for s in streams):
                r[f"{m}/ks"] = _mean([s[m]["ks"] for s in streams])
                r[f"{m}/w1_norm"] = _mean([s[m]["w1_norm"] for s in streams])
        if all("acf_gap" in s for s in streams):
            r["acf_gap"] = _mean([s["acf_gap"] for s in streams])
        st = results.get("sim_stats", {}).get(name)
        if st and all("invalid" in s for s in st):
            r["invalid"] = _mean([s["invalid"] for s in st])
        rows[name] = r
    return {"window": results.get("window"), "rows": rows}


def _floor(entry: dict) -> dict[str, float]:
    for name, r in entry["rows"].items():
        if name.startswith("noise floor"):
            return r
    return {}


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    checked: int = 0
    unbaselined: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def _limit(key: str, base: float, floor: dict[str, float], tol: dict[str, float]) -> float:
    fl = floor.get(key, 0.0)
    fl = fl if math.isfinite(fl) else 0.0
    if key == "invalid":
        return base * (1 + tol["invalid_rel"])
    if key.endswith("/w1_norm"):
        return base * (1 + tol["w1_rel"]) + tol["floor_mult"] * fl
    return base + max(tol["ks_abs"], tol["floor_mult"] * fl)


def check(baseline: dict, current: dict[str, dict]) -> Report:
    """baseline: the parsed baseline file. current: report path -> parsed results.json."""
    tol = DEFAULT_TOLERANCE | baseline.get("tolerance", {})
    out = Report()
    out.unbaselined = sorted(set(current) - set(baseline["reports"]))
    for path, base in baseline["reports"].items():
        if path not in current:
            out.failures.append(f"{path}: report missing")
            continue
        cur = summarize(current[path])
        if cur["window"] != base["window"]:
            out.failures.append(f"{path}: evaluation window changed ({base['window']} -> "
                                f"{cur['window']}); re-baseline deliberately with --update")
            continue
        floor = _floor(base)
        for row, metrics in base["rows"].items():
            if row not in cur["rows"]:
                out.failures.append(f"{path}: row {row!r} missing")
                continue
            for key, b in metrics.items():
                c = cur["rows"][row].get(key)
                out.checked += 1
                if c is None:
                    out.failures.append(f"{path} [{row}] {key}: missing")
                    continue
                if not math.isfinite(b):
                    continue
                if not math.isfinite(c):
                    out.failures.append(f"{path} [{row}] {key}: {c} (baseline {b:.4g})")
                    continue
                lim = _limit(key, b, floor, tol)
                if c > lim + 1e-12:
                    out.failures.append(f"{path} [{row}] {key}: {c:.4g} > limit {lim:.4g} "
                                        f"(baseline {b:.4g})")
    return out


def load_reports(root: Path) -> dict[str, dict]:
    """Every results.json under root, keyed by its path relative to root's parent."""
    return {str(p.relative_to(root.parent)): json.loads(p.read_text())
            for p in sorted(root.rglob("results.json"))}


def make_baseline(current: dict[str, dict], tolerance: dict[str, float] | None = None) -> dict:
    return {"tolerance": tolerance or DEFAULT_TOLERANCE,
            "reports": {k: summarize(v) for k, v in current.items() if "rows" in v}}
