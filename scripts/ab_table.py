"""Markdown table comparing training runs: final and best val bits/event and per-field loss.

uv run python scripts/ab_table.py runs/a runs/b ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    print("| run | layout | params | steps | train s | best val loss (nats/token) | "
          "bits/event | bits/event unmasked | per-field val loss (nats) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for d in map(Path, sys.argv[1:]):
        s = json.loads((d / "train_summary.json").read_text())
        h = min(s["history"], key=lambda e: e["loss"])
        lay = json.loads((d / "tokenizer.json").read_text()).get("layout", "mid_block")
        fields = [k.split("/", 1)[1] for k in h if k.startswith("loss/")]
        per = ", ".join(f"{f} {h['loss/' + f]:.3f}" for f in fields)
        print(f"| {d.name} | {lay} | {s['params']:,} | {s['steps']} | "
              f"{s['train_seconds']:.0f} | {h['loss']:.4f} (step {h['step']}) | "
              f"{h['bits_per_event']:.2f} | {h.get('bits_per_event_unmasked', float('nan')):.2f} "
              f"| {per} |")


if __name__ == "__main__":
    main()
