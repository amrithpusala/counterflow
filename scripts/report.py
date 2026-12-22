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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--train", type=Path)
    args = ap.parse_args()
    r = json.loads(args.results.read_text())
    rows = r["rows"]
    out = []
    for key, label in (("ks", "KS statistic (0 = identical, 1 = disjoint)"),
                       ("w1_norm", "Wasserstein-1 / std of real sample"),
                       ("w1", "Wasserstein-1 in metric units")):
        out.append(f"### {label}\n")
        head = "| source | " + " | ".join(
            f"{m} ({UNITS[m]})" if key == "w1" else m for m in METRICS) + " |"
        out += [head, "|" + "---|" * (len(METRICS) + 1)]
        for name, rs in rows.items():
            out.append(f"| {name} | " + " | ".join(
                fmt([x[m][key] for x in rs], 4 if key == "w1" else 3) for m in METRICS) + " |")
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
    out.append("\n### Decoder repairs (SimStats, mean per stream)\n")
    keys = ["events", "snapped", "add_collisions", "dec_clipped", "uncrossed", "unmatched",
            "one_sided"]
    out += ["| source | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for name, ss in r["sim_stats"].items():
        out.append(f"| {name} | " + " | ".join(
            f"{np.mean([s[k] for s in ss]):,.0f}" for k in keys) + " |")
    g = r["generation"]
    out.append(f"\nGeneration: {g['streams']} streams, {g['steps']:,} sampling steps in "
               f"{g['seconds']:.0f} s ({g['tokens_per_second_per_stream']:.0f} steps/s, each step "
               f"one token for every stream), checkpoint step {g['checkpoint_step']}, "
               f"temperature {g['temperature']}.")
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
