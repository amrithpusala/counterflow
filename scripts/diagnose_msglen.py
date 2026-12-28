"""Why do generated messages carry too many events? The checks behind reports/spread
("Events per message").

uv run python scripts/diagnose_msglen.py --data ~/counterflow-data/live \
    --run ~/counterflow/runs/phase2/e_activity --diag ~/counterflow/runs/diag60/e_activity

- trend: real events per message per 30 min over the whole recording
- calibration: teacher-forced P(same message) on real tokens, by events so far in the
  message (end of train) and overall (the first `--horizon` s of held-out minute
  `--test-min`), against the real rate
- by spread: message size by the spread at the message's start, real (30 min held out)
  against the streams diagnose_spread.py saved in `--diag`
- `--exact-seconds N`: generate N s twice, with the KV cache and with an exact full forward
  over the last ctx tokens at every step (slow: about 75 s of wall time per simulated s)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from counterflow.book import replay
from counterflow.data import load_events, split_by_minutes
from counterflow.generate import generate
from counterflow.model import EventGPT, ModelConfig, field_mask
from counterflow.tokenizer import Tokenizer, activity_per_event

SPREAD_BINS = [(0, 2), (2, 20), (20, 100), (100, 1 << 62)]


class ExactGPT(EventGPT):
    """step() as a full forward over the last ctx tokens: no sliding-cache approximation."""

    def step(self, tok: torch.Tensor, field: int, caches: list[dict[str, Any]],
             spread: torch.Tensor | None = None,
             activity: torch.Tensor | None = None) -> torch.Tensor:
        c, n = caches[0], self.c.ctx
        for k, v in (("t", tok), ("f", field), ("s", spread), ("a", activity)):
            c.setdefault(k, []).append(v)
            c[k] = c[k][-n:]
        sp = torch.stack(c["s"], 1) if spread is not None else None
        ac = torch.stack(c["a"], 1) if activity is not None else None
        return self.forward(torch.stack(c["t"], 1), c["f"][0], sp, ac)[:, -1]


def msg_sizes(frame: pl.DataFrame) -> np.ndarray:
    return frame.group_by("ts_ns", maintain_order=True).len()["len"].to_numpy()


def size_stats(frame: pl.DataFrame) -> dict[str, float]:
    s = msg_sizes(frame)
    return {"messages": len(s), "mean": float(s.mean()), "p50": float(np.median(s)),
            "p90": float(np.percentile(s, 90))}


def by_spread(frame: pl.DataFrame, tick: int) -> list[dict[str, float]]:
    g = frame.group_by("ts_ns", maintain_order=True).agg(
        pl.len().alias("n"), pl.col("spread").first().alias("sp"))
    t, n = g["sp"].to_numpy() // tick, g["n"].to_numpy()
    out = []
    for lo, hi in SPREAD_BINS:
        s = (t >= lo) & (t < hi)
        out.append({"lo": lo, "share": float(s.mean()),
                    "mean": float(n[s].mean()) if s.any() else float("nan")})
    return out


def load_model(run: Path, cls: type[EventGPT] = EventGPT,
               dev: torch.device | None = None) -> EventGPT:
    ck = torch.load(run / "model.pt", map_location="cpu")
    m = cls(ModelConfig(**ck["config"]))
    m.load_state_dict(ck["state"])
    return m.to(dev or torch.device("cpu")).eval()


@torch.no_grad()
def p_same(model: EventGPT, tok: Tokenizer, frame: pl.DataFrame, act: np.ndarray,
           first_event: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Teacher-forced P(dt0) for each event from `first_event` on (each scored with at least
    half a window of context), the real outcome, and the events already in the message."""
    lay = tok.layout
    tpe = lay.tokens_per_event
    x, sp = tok.encode(frame), tok.encode_spread(frame)
    ac = np.repeat(act, tpe)
    ctx, fm = model.c.ctx, field_mask(lay, torch.device("cpu"))
    half = ctx // 2 // tpe * tpe
    ps, ys, ks = [], [], []
    s = max(first_event * tpe - half, 0)
    while s + ctx <= len(x):
        def win(a: np.ndarray, s: int = s) -> torch.Tensor:
            return torch.from_numpy(a[s : s + ctx]).long()[None]
        lg = model(win(x), 0, win(sp) if model.spread is not None else None,
                   win(ac) if model.activity is not None else None)[0]
        ev = x[s : s + ctx].reshape(-1, tpe)
        same = ev[:, lay.dt_pos] == lay.dt0
        k = np.zeros(len(ev), np.int64)  # events already in the message before event i
        for i in range(1, len(ev)):
            k[i] = k[i - 1] + 1 if same[i] else 0
        lo = max(len(ev) // 2, first_event - s // tpe)
        for i in range(lo, len(ev)):
            p = torch.softmax(lg[i * tpe - 1] + fm[lay.dt_pos], -1)[lay.dt0].item()
            ps.append(p)
            ys.append(bool(same[i]))
            ks.append(k[i - 1] + 1)
        s += half
    return np.array(ps), np.array(ys), np.array(ks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True,
                    help="one or more data directories, merged in exchange time")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--diag", type=Path, required=True,
                    help="diagnose_spread.py output with stream*.parquet")
    ap.add_argument("--out", type=Path, default=None, help="default: <diag>/msglen.json")
    ap.add_argument("--test-min", type=int, default=390)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--exact-seconds", type=int, default=0)
    args = ap.parse_args()

    m = args.test_min
    events = load_events(args.data, "coinbase", "BTC-USD")
    split = split_by_minutes(events, {"train": (0, m), "test": (m, m + 30)})
    tok = Tokenizer.load(args.run / "tokenizer.json")
    tick = tok.tick
    cut, _ = split.boundaries["test"]
    end = cut + args.horizon * 10**9
    tr, te = split.frame("train"), split.frame("test")
    head = te.filter(te["ts_ns"] < end)
    res: dict[str, Any] = {}

    full = split_by_minutes(events, {"all": (0, 10**6)}).frame("all")  # whole recording
    t0 = int(full["ts_ns"][0])
    g = full.group_by("ts_ns", maintain_order=True).len().with_columns(
        ((pl.col("ts_ns") - t0) // (30 * 60 * 10**9)).alias("w"))
    tr30 = g.group_by("w").agg(pl.col("len").mean()).sort("w")["len"].to_list()
    res["trend_events_per_msg_30min"] = [round(v, 1) for v in tr30]

    model = load_model(args.run)
    hist = 20_000
    fr = pl.concat([tr.tail(hist), head])
    act = activity_per_event(np.concatenate([tr["ts_ns"].to_numpy(),
                                             head["ts_ns"].to_numpy()]))[-fr.height :]
    ps, ys, _ = p_same(model, tok, fr, act, hist)
    res["held_out_calibration"] = {
        "events": len(ys), "model_p_same": float(ps.mean()), "real_p_same": float(ys.mean()),
        "implied_size_model": float(1 / (1 - ps.mean())),
        "implied_size_real": float(1 / (1 - ys.mean()))}
    tail = tr.tail(hist)
    act_t = activity_per_event(tr["ts_ns"].to_numpy())[-hist:]
    ps, ys, ks = p_same(model, tok, tail, act_t, hist // 2)
    rows = []
    for lo, hi in [(1, 2), (2, 3), (3, 5), (5, 9), (9, 16), (16, 32), (32, 1 << 30)]:
        s = (ks >= lo) & (ks < hi)
        if s.any():
            rows.append({"k": lo, "n": int(s.sum()), "model": float(ps[s].mean()),
                         "real": float(ys[s].mean())})
    res["train_tail_calibration_by_k"] = rows

    res["by_spread"] = {"real_30min": by_spread(te, tick), "real": by_spread(head, tick)}
    res["sizes"] = {"real": size_stats(head)}
    for p in sorted(args.diag.glob("stream*.parquet")):
        f = replay(pl.read_parquet(p)).frame
        f = f.filter((f["ts_ns"] >= cut) & (f["ts_ns"] < end))
        res["by_spread"][p.stem] = by_spread(f, tick)
        res["sizes"][p.stem] = size_stats(f)

    if args.exact_seconds:
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        e2 = cut + args.exact_seconds * 10**9
        start_ts = int(tr["ts_ns"][-1])
        res["exact"] = {"real": size_stats(te.filter(te["ts_ns"] < e2))}
        for name, cls in (("cache", EventGPT), ("exact", ExactGPT)):
            mm = load_model(args.run, cls, dev)
            t = time.time()
            gen = generate(mm, tok, tok.encode(tr)[-mm.c.ctx :], split.book_at(cut), start_ts,
                           e2 - start_ts, 2, seed=0, mask="full",
                           prompt_spread=tok.encode_spread(tr)[-mm.c.ctx :],
                           history_ts=tr["ts_ns"].to_numpy())
            for i, sim in enumerate(gen.sims):
                f = replay(sim.events()).frame
                res["exact"][f"{name}{i}"] = size_stats(f.filter(
                    (f["ts_ns"] >= cut) & (f["ts_ns"] < e2)))
            res["exact"][f"{name}_wall_s"] = time.time() - t

    out = args.out or args.diag / "msglen.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
