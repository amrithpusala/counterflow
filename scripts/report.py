"""Render reports/<phase>/results.json (+ the training summary) as markdown tables.

uv run python scripts/report.py --results reports/phase1/results.json \
    --train runs/phase1/train_summary.json > reports/phase1/tables.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = ("spread", "returns", "inter_arrival", "order_size", "vol_clustering")
UNITS = {"spread": "ticks", "returns": "bp", "inter_arrival": "s", "order_size": "BTC",
         "vol_clustering": "bp"}


def fmt(vals: list[float], digits: int = 3) -> str:
    a = np.array(vals, dtype=float)
    if len(a) == 1:
        return f"{a[0]:.{digits}f}"
    return f"{a.mean():.{digits}f} ± {a.std():.{digits}f}"


RENAME = {"model + book mask": "model + level mask"}  # name used before the full mask existed
INVALID_KEYS = ("unmatched", "snapped", "add_collisions", "crossing_adds", "one_sided",
                "crossed_groups")


def merge(rs: list[dict], concat: bool = False) -> dict:
    """Later files add rows the first lacks. concat: files are different windows; rows of the
    same name are pooled (std is then over windows x streams)."""
    def ren(d: dict) -> dict:
        return {RENAME.get(k, k): v for k, v in d.items()}

    base = rs[0]
    for k in ("rows", "sim_stats", "summaries", "acf", "generation", "constraint"):
        base[k] = ren(base.get(k, {}))
        for other in rs[1:]:
            for name, v in ren(other.get(k, {})).items():
                if name not in base[k]:
                    base[k][name] = v
                elif concat and isinstance(v, list):
                    base[k][name] = base[k][name] + v
                elif concat and k == "generation":
                    g = base[k][name]
                    g["steps"] += v["steps"]
                    g["seconds"] += v["seconds"]
                    g["steps_per_second"] = g["steps"] / g["seconds"]
    return base


def invalid_cell(ss: list[dict]) -> str:
    """Mean invalid events + states per stream. Runs from before crossing ADDs were counted
    are a lower bound (shown with >=)."""
    vals = [sum(s.get(k, 0) for k in INVALID_KEYS) for s in ss]
    prefix = "" if all("crossing_adds" in s for s in ss) else "≥ "
    return f"{prefix}{np.mean(vals):,.0f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, nargs="+", required=True,
                    help="results.json files; later files add their model rows to the first")
    ap.add_argument("--concat", action="store_true",
                    help="the files are different test windows: pool rows of the same name")
    ap.add_argument("--train", type=Path)
    args = ap.parse_args()
    r = merge([json.loads(p.read_text()) for p in args.results], args.concat)
    rows = r["rows"]
    out = []
    for key, label in (("ks", "KS statistic (0 = identical, 1 = disjoint)"),
                       ("w1_norm", "Wasserstein-1 / std of real sample"),
                       ("w1", "Wasserstein-1 in metric units")):
        out.append(f"### {label}\n")
        extra = key == "ks"  # book-validity and drain columns, once
        head = "| source | " + " | ".join(
            f"{m} ({UNITS[m]})" if key == "w1" else m for m in METRICS) + (
            " | invalid states | DEL per ADD | DELs at touch |" if extra else " |")
        out += [head, "|" + "---|" * (len(METRICS) + 1 + 3 * extra)]
        for name, rs in rows.items():
            line = f"| {name} | " + " | ".join(
                fmt([x[m][key] for x in rs], 4 if key == "w1" else 3) for m in METRICS) + " |"
            if extra:
                ss = r["sim_stats"].get(name, [{}])
                has_p = "del_per_add" in ss[0]
                line += (f" {invalid_cell(ss) if 'events' in ss[0] else '—'} | "
                         + (f"{fmt([x['del_per_add'] for x in ss], 2)} | "
                            f"{fmt([100 * x['del_at_touch'] for x in ss], 1)}% |"
                            if has_p else "— | — |"))
            out.append(line)
        if "real held-out" in r["sim_stats"] and extra:
            rp = r["sim_stats"]["real held-out"]
            out.append("| real held-out | " + " | ".join("—" for _ in METRICS)
                       + f" | 0 | {fmt([x['del_per_add'] for x in rp], 2)} | "
                       f"{fmt([100 * x['del_at_touch'] for x in rp], 1)}% |")
        out.append("")
    out.append("### Volatility clustering: mean |ACF(|r|) gap| over lags 1-30 s\n")
    out += ["| source | acf gap |", "|---|---|"]
    for name, rs in rows.items():
        out.append(f"| {name} | {fmt([x['acf_gap'] for x in rs])} |")
    real_acf = np.array(r["acf"]["real"][0])
    out.append(f"\nReal ACF(|r|) at lags 1, 5, 10: {real_acf[0]:.3f}, {real_acf[4]:.3f}, "
               f"{real_acf[9]:.3f}\n")
    out.append("### Medians and p99 (real vs each source, pooled over streams)\n")
    out += ["| source | " + " | ".join(f"{m} med / p99" for m in METRICS) + " |",
            "|" + "---|" * (len(METRICS) + 1)]
    rs_ = r["real_summary"]
    out.append("| real held-out | " + " | ".join(
        f"{rs_.get(f'{m}/median', np.nan):.4g} / {rs_.get(f'{m}/p99', np.nan):.4g}"
        for m in METRICS) + " |")
    for name, sums in r["summaries"].items():
        cells = []
        for m in METRICS:
            med = np.mean([s.get(f"{m}/median", np.nan) for s in sums])
            p99 = np.mean([s.get(f"{m}/p99", np.nan) for s in sums])
            cells.append(f"{med:.4g} / {p99:.4g}")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("\n### Decoder repairs and invalid states (SimStats, mean per stream)\n")
    out.append("invalid = unmatched + snapped + add_collisions + crossing_adds + one_sided + "
               "crossed_groups (target 0). dec_clipped is a size repair, counted separately. "
               "Runs made before crossing_adds was counted show it as 0, so their invalid count "
               "is a lower bound.\n")
    keys = ["events", "snapped", "unmatched", "add_collisions", "crossing_adds", "one_sided",
            "crossed_groups", "uncrossed", "dec_clipped", "far_resolved", "far_redrawn"]
    out += ["| source | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for name, ss in r["sim_stats"].items():
        if "events" not in ss[0]:
            continue
        out.append(f"| {name} | " + " | ".join(
            f"{np.mean([s.get(k, 0) for s in ss]):,.0f}" for k in keys) + " |")
    pk = ["del_at_touch", "add_inside_spread", "del_per_add"]
    out.append("\n### Placement (mean per stream)\n")
    out.append("del_at_touch = share of DELs at or inside the same-side best; add_inside_spread "
               "= share of ADDs inside the spread; del_per_add = DEL count / ADD count.\n")
    out += ["| source | " + " | ".join(pk) + " |", "|" + "---|" * (len(pk) + 1)]
    for name, ss in r["sim_stats"].items():
        if pk[0] in ss[0]:
            out.append(f"| {name} | " + " | ".join(
                f"{np.mean([s[k] for s in ss]):.3f}" for k in pk) + " |")
    gens = r["generation"]
    if "steps" in gens:  # Phase 1 format: one model row
        gens = {"model": gens}
    out.append("")
    for name, g in gens.items():
        sps = g.get("steps_per_second", g.get("tokens_per_second_per_stream", 0.0))
        out.append(f"Generation ({name}): {g['streams']} streams, {g['steps']:,} sampling steps "
                   f"in {g['seconds']:.0f} s ({sps:.0f} steps/s; one step = one token per "
                   f"stream), checkpoint step {g['checkpoint_step']}, temperature "
                   f"{g['temperature']}.")
    for name, cs in r.get("constraint", {}).items():
        ck = list(cs[0])
        out.append(f"\nBook mask ({name}), mean per stream: " + ", ".join(
            f"{k}={np.mean([c[k] for c in cs]):,.0f}" for k in ck) + ".")
    if args.train:
        t = json.loads(args.train.read_text())
        out.append(f"\nTraining: {t['params']:,} params, {t['steps']} steps in "
                   f"{t['train_seconds']:.0f} s ({t['tokens_per_second']:,.0f} tokens/s on MPS), "
                   f"best val loss {t['best_val_loss']:.4f} nats/token. Hawkes: "
                   f"mu={t['hawkes']['mu']:.3f}/s, alpha={t['hawkes']['alpha']:.3g}/s, "
                   f"beta={t['hawkes']['beta']:.3g}/s, branching={t['hawkes']['branching']:.3g}.")
    print("\n".join(out))


if __name__ == "__main__":
    main()
