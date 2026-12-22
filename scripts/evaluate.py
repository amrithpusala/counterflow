"""Phase 1 evaluation: real held-out vs model vs Hawkes on the 5 metrics.

uv run python scripts/evaluate.py --data ~/counterflow-data/run-2026-12-21 --run runs/phase1

Rows of the report, each compared with the real held-out window [24, 30) min:
- noise floor : real [18, 24) min (two real windows; nothing can be expected to beat this)
- tokenizer   : the real held-out tokens decoded by the Simulator (ceiling of the encoding)
- model       : EventGPT continuations of the last 170 real events (ctx) before minute 24
- hawkes      : Hawkes message arrivals with i.i.d. train marks
Generated rows have several independent streams; the report gives the mean and std.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from counterflow import metrics as M
from counterflow.book import replay
from counterflow.data import load_events, split_by_minutes
from counterflow.generate import decode_tokens, generate
from counterflow.hawkes import HawkesBaseline
from counterflow.model import EventGPT, ModelConfig
from counterflow.tokenizer import Tokenizer

PARTS = {"train": (0, 24), "floor": (18, 24), "test": (24, 30)}
HORIZON_S = 360


def score(ref: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict:
    out = {m: asdict(M.distance(ref[m], other[m])) for m in M.METRICS}
    out["acf_gap"] = M.acf_gap(M.acf_abs_returns(ref["returns"]),
                               M.acf_abs_returns(other["returns"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--exchange", default="coinbase")
    ap.add_argument("--symbol", default="BTC-USD")
    ap.add_argument("--run", type=Path, default=Path("runs/phase1"))
    ap.add_argument("--report", type=Path, default=Path("reports/phase1"))
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--horizon", type=int, default=HORIZON_S, help="seconds (smoke tests)")
    args = ap.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)

    split = split_by_minutes(load_events(args.data, args.exchange, args.symbol), PARTS)
    tok = Tokenizer.load(args.run / "tokenizer.json")
    cut, _ = split.boundaries["test"]
    end = cut + args.horizon * 10**9
    train = split.frame("train")
    start_ts = int(train["ts_ns"][-1])
    book = split.book_at(cut)
    real = M.samples(split.replay, cut, end, tok.tick)
    rows: dict[str, list[dict]] = {}
    sims_stats: dict[str, list[dict]] = {}
    acfs: dict[str, list[np.ndarray]] = {"real": [M.acf_abs_returns(real["returns"])]}
    pooled: dict[str, list[dict[str, np.ndarray]]] = {}

    lo, hi = split.boundaries["floor"]
    floor = M.samples(split.replay, lo, hi, tok.tick)
    rows["noise floor (real 18-24 min)"] = [score(real, floor)]
    pooled["noise floor (real 18-24 min)"] = [floor]

    test_tokens = tok.encode(split.frame("test"), prev_ts=start_ts)
    sim = decode_tokens(tok, test_tokens, book, start_ts, end - start_ts, seed=args.seed)
    s = M.samples(replay(sim.events()), cut, end, tok.tick)
    rows["tokenizer ceiling (real tokens)"] = [score(real, s)]
    sims_stats["tokenizer ceiling (real tokens)"] = [asdict(sim.stats)]
    pooled["tokenizer ceiling (real tokens)"] = [s]

    with open(args.run / "hawkes.pkl", "rb") as fh:
        hk_d = pickle.load(fh)
    hk = HawkesBaseline(hk_d["params"], hk_d["group_sizes"], hk_d["marks"], tok.dt_bin,
                        tok.layout)
    rng = np.random.default_rng(args.seed)
    name = "hawkes"
    rows[name], sims_stats[name], pooled[name], acfs[name] = [], [], [], []
    for i in range(args.streams):
        toks = hk.generate(args.horizon + 5, rng)
        sim = decode_tokens(tok, toks, book, start_ts, end - start_ts, seed=args.seed + i)
        s = M.samples(replay(sim.events()), cut, end, tok.tick)
        rows[name].append(score(real, s))
        sims_stats[name].append(asdict(sim.stats))
        pooled[name].append(s)
        acfs[name].append(M.acf_abs_returns(s["returns"]))
    print("hawkes done", flush=True)

    ck = torch.load(args.run / "model.pt", map_location="cpu")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = EventGPT(ModelConfig(**ck["config"])).to(dev)
    model.load_state_dict(ck["state"])
    prompt = tok.encode(train)[-model.c.ctx :]
    t = time.time()
    g = generate(model, tok, prompt, book, start_ts, end - start_ts, args.streams,
                 seed=args.seed, temperature=args.temperature)
    print(f"model generation: {g.steps:,} steps x {args.streams} streams in {g.seconds:.0f}s")
    name = "model"
    rows[name], sims_stats[name], pooled[name], acfs[name] = [], [], [], []
    for sim in g.sims:
        s = M.samples(replay(sim.events()), cut, end, tok.tick)
        rows[name].append(score(real, s))
        sims_stats[name].append(asdict(sim.stats))
        pooled[name].append(s)
        acfs[name].append(M.acf_abs_returns(s["returns"]))
    gen_info = {"steps": g.steps, "seconds": g.seconds, "streams": args.streams,
                "tokens_per_second_per_stream": g.steps / g.seconds,
                "wall_seconds": time.time() - t, "checkpoint_step": ck["step"],
                "checkpoint_val_loss": ck["val_loss"], "temperature": args.temperature}

    result = {"real_summary": M.summary(real), "rows": rows, "sim_stats": sims_stats,
              "generation": gen_info,
              "summaries": {k: [M.summary(x) for x in v] for k, v in pooled.items()},
              "acf": {k: [a.tolist() for a in v] for k, v in acfs.items()},
              "window": {"start_ns": cut, "end_ns": end, "seconds": args.horizon}}
    (args.report / "results.json").write_text(json.dumps(result, indent=2))
    plot(real, pooled, acfs, args.report)
    print_table(rows)


def print_table(rows: dict[str, list[dict]]) -> None:
    for name, rs in rows.items():
        cells = []
        for m in M.METRICS:
            w = np.array([r[m]["w1_norm"] for r in rs])
            k = np.array([r[m]["ks"] for r in rs])
            cells.append(f"{m}: W1n {w.mean():.3f} KS {k.mean():.3f}")
        gap = np.mean([r["acf_gap"] for r in rs])
        print(f"{name:34s} | " + " | ".join(cells) + f" | acf_gap {gap:.3f}")


def plot(real: dict, pooled: dict, acfs: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    titles = {"spread": "spread (ticks, 100 ms grid)", "returns": "1 s returns (bp)",
              "inter_arrival": "message inter-arrival (s)", "order_size": "ADD/INC size (BTC)",
              "vol_clustering": "30 s realized vol (bp)"}
    colors = {"real": "#111111", "model": "#1f6feb", "hawkes": "#d1495b",
              "tokenizer ceiling (real tokens)": "#8a8a8a"}
    for ax, m in zip(axes.flat, M.METRICS, strict=False):
        series = {"real": real[m]}
        for k in ("tokenizer ceiling (real tokens)", "model", "hawkes"):
            series[k] = np.concatenate([s[m] for s in pooled[k]])
        for k, v in series.items():
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            x = np.sort(v)
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=k, color=colors[k],
                    lw=2 if k == "real" else 1.3, ls="--" if "ceiling" in k else "-")
        if m in ("inter_arrival", "order_size"):
            ax.set_xscale("log")
        ax.set_title(titles[m])
        ax.set_ylabel("CDF")
    ax = axes.flat[-1]
    lags = np.arange(1, M.ACF_LAGS + 1)
    for k, v in acfs.items():
        ax.plot(lags, np.nanmean(np.array(v), axis=0), label=k, color=colors.get(k, "gray"))
    ax.set_title("ACF of |1 s returns|")
    ax.set_xlabel("lag (s)")
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "metrics.png", dpi=120)


if __name__ == "__main__":
    main()
