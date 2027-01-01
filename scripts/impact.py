"""Market-impact eval: does the model reproduce the square-root law?

uv run python scripts/impact.py --data ~/counterflow-data/run-2026-12-21 --run runs/phase2 \
    --report reports/impact-phase2

A model trained on other minutes needs --parts, e.g. model F (trained on minutes 0-360 of the
live recording): --parts '{"train":[0,360]}'.

The start book and prompt come from the end of the train window (the held-out window makes no
choice here either). From that book, market orders of log-spaced sizes (multiples of the
median best-level size of the train window, the volume scale V) are injected after
--delay seconds, buys and sells alike. Each one is paired with the same stream without the
order (counterflow.rollout), and the signed mid difference is measured at each horizon.
counterflow.impact fits I = Y sigma (Q/V)^delta, where sigma is the no-order mid's volatility
over the same horizon.

--simulator hawkes runs the run's Hawkes baseline (hawkes.pkl) through the same sweep: its
message arrivals and marks don't depend on the book, so its impact is the order's own updates
plus marks placed relative to the moved best prices, with no reaction. It is decoded with
mask "none", as in evaluate.py, so both arms of a pair keep the same message times.

Runs on CPU by default (--device). Writes results.json, README.md and impact.png.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from counterflow.data import load_events, split_by_minutes
from counterflow.hawkes import HawkesBaseline
from counterflow.impact import Sweep, hawkes_simulator, model_simulator, sweep
from counterflow.serve.store import load_run

PARTS = {"train": (0, 24), "test": (24, 30)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True,
                    help="one or more data directories, merged in exchange time")
    ap.add_argument("--exchange", default="coinbase")
    ap.add_argument("--symbol", default="BTC-USD")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--pairs", type=int, default=32, help="streams per size and side")
    ap.add_argument("--multiples", type=float, nargs="+",
                    default=[0.1, 0.25, 0.5, 1, 2, 4, 8, 16], help="sizes in units of V")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds before the order")
    ap.add_argument("--horizons", type=float, nargs="+", default=[0.5, 2, 10, 30])
    ap.add_argument("--mask", default="full", choices=["none", "levels", "full"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--simulator", default="model", choices=["model", "hawkes"])
    ap.add_argument("--parts", type=json.loads, default=PARTS,
                    help='JSON minutes; only "train" is used: the start book and prompt come '
                         'from its end')
    args = ap.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)

    lm = load_run(args.run, args.device)
    tok, model = lm.tok, lm.model
    split = split_by_minutes(load_events(args.data, args.exchange, args.symbol), args.parts)
    train = split.frame("train")
    start_ts = int(train["ts_ns"][-1])
    book = split.book_at(start_ts + 1)
    volume = median_best_size(split.replay.frame, *split.boundaries["train"])
    sizes = sorted({max(int(volume * m), 1) for m in args.multiples})
    print(f"V = median best-level size = {volume / 1e8:.6f}, sizes {[s / 1e8 for s in sizes]}",
          flush=True)
    if args.simulator == "hawkes":
        with open(args.run / "hawkes.pkl", "rb") as fh:
            hk_d = pickle.load(fh)
        hk = HawkesBaseline(hk_d["params"], hk_d["group_sizes"], hk_d["marks"], tok.dt_bin,
                            tok.layout)
        args.mask = "none"
        sim = hawkes_simulator(hk, tok, book, start_ts, delay_ns=int(args.delay * 1e9),
                               after_ns=int(max(args.horizons) * 1e9), pairs=args.pairs)
    else:
        prompt = tok.encode(train)[-model.c.ctx :]
        sim = model_simulator(model, tok, prompt, book, start_ts,
                              delay_ns=int(args.delay * 1e9),
                              after_ns=int(max(args.horizons) * 1e9), pairs=args.pairs,
                              mask=args.mask, temperature=args.temperature,
                              prompt_spread=tok.encode_spread(train)[-model.c.ctx :],
                              history_ts=train["ts_ns"].to_numpy())
    t = time.time()
    s = sweep(sim, sizes, volume, args.horizons, seed=args.seed, n_boot=args.boot)
    secs = time.time() - t
    out = s.to_dict() | {"run": str(args.run), "model": lm.info(),
                         "simulator": args.simulator, "mask": args.mask,
                         "pairs": args.pairs, "delay_s": args.delay, "seconds": secs,
                         "start_ts_ns": start_ts, "parts": args.parts, "device": args.device,
                         "torch": torch.__version__}
    (args.report / "results.json").write_text(json.dumps(out, indent=2))
    (args.report / "README.md").write_text(report_md(s, out))
    plot(s, args.report / "impact.png")
    print(report_md(s, out))


def median_best_size(frame: pl.DataFrame, lo: int, hi: int) -> int:
    """Median new size of updates at the reference best bid or ask in [lo, hi) (a replay
    frame; deletes excluded). Sampled per update, not time-weighted."""
    f = frame.filter((pl.col("ts_ns") >= lo) & (pl.col("ts_ns") < hi))
    bb = (f["mid2"] - f["spread"]) // 2
    ba = (f["mid2"] + f["spread"]) // 2
    at = f.filter(((pl.col("side") == 0) & (pl.col("price") == bb))
                  | ((pl.col("side") == 1) & (pl.col("price") == ba)))
    sizes = at["size"].to_numpy()
    sizes = sizes[sizes > 0]
    if not len(sizes):
        raise SystemExit("no events at the touch in the train window")
    return int(np.median(sizes))


def report_md(s: Sweep, out: dict) -> str:
    lines = [f"# Market impact ({out['run']}, {out.get('simulator', 'model')}, mask "
             f"{out['mask']})", "",
             f"{out['pairs']} pairs per size and side, order {out['delay_s']} s after the "
             f"start, V = {s.volume / 1e8:.6f} (median best-level size). "
             f"{out['seconds']:.0f} s on {out['device']}.", "",
             "Impact is the signed mid difference between the paired streams with and without "
             "the order (positive = in the order's direction), mean ± standard error. The jump is "
             "the mid change made by the order's own updates, before the model reacts.", "",
             "| Q/V | fill ratio | levels touched | jump (ticks) | "
             + " | ".join(f"I @ {h:g} s (bp)" for h in s.horizons_s) + " |",
             "|---|---|---|---|" + "---|" * len(s.horizons_s)]
    for p in s.points:
        cells = [f"{m:.3f} ± {e:.3f}" for m, e in zip(p.mean_bp, p.se_bp, strict=True)]
        lines.append(f"| {p.q_over_v:.3g} | {p.fill_ratio:.2f} | {_num(p.levels_hit, 1)} | "
                     f"{_num(p.jump_ticks, 1)} | " + " | ".join(cells) + " |")
    if all(p.mean_ticks is not None for p in s.points):
        lines += ["", "| Q/V | " + " | ".join(f"I @ {h:g} s (ticks)" for h in s.horizons_s)
                  + " |", "|---|" + "---|" * len(s.horizons_s)]
        for p in s.points:
            assert p.mean_ticks is not None and p.se_ticks is not None
            cells = [f"{m:.1f} ± {e:.1f}" for m, e in zip(p.mean_ticks, p.se_ticks,
                                                         strict=True)]
            lines.append(f"| {p.q_over_v:.3g} | " + " | ".join(cells) + " |")
    lines += ["", "| horizon | sigma (bp) | delta [95% CI] | Y [95% CI] | Y at delta = 0.5 |",
              "|---|---|---|---|---|"]
    for f in s.fits:
        if not f.ok:
            lines.append(f"| {f.horizon_s:g} s | {f.sigma_bp:.3f} | no fit ({f.n_sizes} usable "
                         "sizes) | | |")
            continue
        lines.append(f"| {f.horizon_s:g} s | {f.sigma_bp:.3f} | {f.delta:.2f} "
                     f"[{f.delta_ci[0]:.2f}, {f.delta_ci[1]:.2f}] | {f.y:.2f} "
                     f"[{f.y_ci[0]:.2f}, {f.y_ci[1]:.2f}] | {f.y_sqrt:.2f} "
                     f"[{f.y_sqrt_ci[0]:.2f}, {f.y_sqrt_ci[1]:.2f}] |")
    return "\n".join(lines) + "\n"


def _num(x: float | None, digits: int) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def plot(s: Sweep, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.array([p.q_over_v for p in s.points])
    for i, h in enumerate(s.horizons_s):
        y = np.array([p.mean_bp[i] for p in s.points])
        e = np.array([p.se_bp[i] for p in s.points])
        (line,) = ax.plot(x, y, "o", label=f"{h:g} s")
        ax.errorbar(x, y, yerr=1.96 * e, fmt="none", color=line.get_color(), alpha=0.6)
        f = s.fits[i]
        if f.ok:
            xx = np.geomspace(x.min(), x.max(), 50)
            ax.plot(xx, f.y * f.sigma_bp * xx**f.delta, color=line.get_color(), lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Q / V")
    ax.set_ylabel("impact (bp, signed)")
    ax.axhline(0, color="#888", lw=0.5)
    ax.legend(title="horizon")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    main()
