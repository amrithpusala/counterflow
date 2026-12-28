"""Why does the generated spread widen? Placement and rates near the touch, real vs model.

uv run python scripts/diagnose_spread.py --data ~/counterflow-data/live \
    --run ~/counterflow/runs/phase2/c_touch_dt_9m --out runs/diag

Generates `--horizon` seconds from the start of the held-out window (book mask "full") and
compares with the real events of the same span:
- event/message rates, type mix
- touch offset of ADDs and DELs (signed ticks from the same-side best of the reference book;
  < 0 is inside the spread)
- per-second rates of the events that move the touch: ADDs inside the spread, DELs at it
- the spread and the depth near the touch, sampled once a second
Generated events are saved as parquet so the analysis can be rerun without the model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from counterflow.book import ASK, BID, Book, EventType, replay
from counterflow.data import load_events, split_by_minutes
from counterflow.generate import generate
from counterflow.model import EventGPT, ModelConfig
from counterflow.tokenizer import Tokenizer, touch_offset

ADD_BINS = [(-10**9, -1), (0, 0), (1, 1), (2, 4), (5, 19), (20, 10**9)]
DEL_BINS = ADD_BINS[1:]


def binned(d: np.ndarray, bins: list[tuple[int, int]]) -> dict[str, float]:
    out = {}
    for lo, hi in bins:
        key = "<0" if hi < 0 else (str(lo) if lo == hi else (f">={lo}" if hi >= 10**9
                                                              else f"{lo}-{hi}"))
        out[key] = float(((d >= lo) & (d <= hi)).mean()) if d.size else 0.0
    return out


def depth_series(book0: Book, frame: pl.DataFrame, t0: int, seconds: int, tick: int,
                 near: int = 10) -> dict[str, np.ndarray]:
    """Spread and levels within `near` ticks of the own-side best, at each whole second."""
    book = Book()
    for s in (BID, ASK):
        for p, q in book0.sides[s].items():
            book.apply(s, int(p), int(q))
    ts, side, price, size = (frame[c].to_numpy() for c in ("ts_ns", "side", "price", "size"))
    spread, nb, na, nlev = [], [], [], []
    i = 0
    for k in range(1, seconds + 1):
        t = t0 + k * 10**9
        while i < len(ts) and ts[i] < t:
            book.apply(int(side[i]), int(price[i]), int(size[i]))
            i += 1
        bb, ba = book.best_bid(), book.best_ask()
        if bb is None or ba is None:
            break
        spread.append((ba - bb) // tick)
        b, a = book.sides[BID], book.sides[ASK]
        nb.append(sum(1 for p in b.irange(bb - near * tick, bb)))
        na.append(sum(1 for p in a.irange(ba, ba + near * tick)))
        nlev.append(len(b) + len(a))
    return {"spread": np.asarray(spread), "bid_near": np.asarray(nb),
            "ask_near": np.asarray(na), "levels": np.asarray(nlev)}


def describe(frame: pl.DataFrame, book0: Book, t0: int, seconds: int, tick: int) -> dict:
    bb = (frame["mid2"] - frame["spread"]).to_numpy() // 2
    ba = (frame["mid2"] + frame["spread"]).to_numpy() // 2
    d = touch_offset(frame["price"].to_numpy(), frame["side"].to_numpy(), bb, ba, tick)
    t = frame["type"].to_numpy()
    sp = frame["spread"].to_numpy() // tick
    msgs = frame["ts_ns"].n_unique()
    add, dele = t == EventType.ADD, t == EventType.DEL
    tight = sp <= 1  # reference spread one tick: an ADD can't go inside it
    dep = depth_series(book0, frame, t0, seconds, tick)
    sp_s = dep["spread"]
    return {
        "events_per_s": frame.height / seconds, "messages_per_s": msgs / seconds,
        "events_per_message": frame.height / max(msgs, 1),
        "type_mix": {e.name: float((t == e).mean()) for e in
                     (EventType.ADD, EventType.DEL, EventType.INC, EventType.DEC)},
        "add_offset": binned(d[add], ADD_BINS), "del_offset": binned(d[dele], DEL_BINS),
        "per_s": {
            "add_inside_spread": float((add & (d < 0)).sum() / seconds),
            "add_at_touch": float((add & (d == 0)).sum() / seconds),
            "del_at_touch": float((dele & (d == 0)).sum() / seconds),
            "add_within_2": float((add & (d <= 2)).sum() / seconds),
            "del_within_2": float((dele & (d <= 2)).sum() / seconds),
        },
        "add_inside_when_wide": float((d[add & ~tight] < 0).mean()) if (add & ~tight).any()
        else float("nan"),
        "spread_s": {"p50": float(np.median(sp_s)) if sp_s.size else float("nan"),
                     "p90": float(np.quantile(sp_s, 0.9)) if sp_s.size else float("nan"),
                     "share_1tick": float((sp_s <= 1).mean()) if sp_s.size else float("nan"),
                     "every_10s": sp_s[9::10].tolist()},
        "near10_per_side": float((dep["bid_near"].mean() + dep["ask_near"].mean()) / 2)
        if sp_s.size else float("nan"),
        "levels_every_10s": dep["levels"][9::10].tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True,
                    help="one or more data directories, merged in exchange time")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-min", type=int, default=390)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true", help="read saved streams, don't generate")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    m = args.test_min
    split = split_by_minutes(load_events(args.data, "coinbase", "BTC-USD"),
                             {"train": (0, m), "test": (m, m + 30)})
    tok = Tokenizer.load(args.run / "tokenizer.json")
    cut, _ = split.boundaries["test"]
    end = cut + args.horizon * 10**9
    book = split.book_at(cut)
    train = split.frame("train")
    start_ts = int(train["ts_ns"][-1])

    tf = split.frame("test")
    real = tf.filter(tf["ts_ns"] < end)
    res: dict[str, object] = {"real": describe(real, book, cut, args.horizon, tok.tick)}

    paths = [args.out / f"stream{i}.parquet" for i in range(args.streams)]
    if not args.reuse:
        ck = torch.load(args.run / "model.pt", map_location="cpu")
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model = EventGPT(ModelConfig(**ck["config"])).to(dev)
        model.load_state_dict(ck["state"])
        prompt = tok.encode(train)[-model.c.ctx:]
        psp = tok.encode_spread(train)[-model.c.ctx:] if model.spread is not None else None
        t = time.time()
        g = generate(model, tok, prompt, book, start_ts, end - start_ts, args.streams,
                     seed=args.seed, mask="full", prompt_spread=psp,
                     history_ts=train["ts_ns"].to_numpy())
        res["generation"] = {"steps": g.steps, "seconds": g.seconds,
                             "steps_per_s": g.steps / g.seconds, "wall": time.time() - t}
        for sim, p in zip(g.sims, paths, strict=True):
            sim.events().write_parquet(p)
    for i, p in enumerate(paths):
        fr = replay(pl.read_parquet(p)).frame
        fr = fr.filter((fr["ts_ns"] >= cut) & (fr["ts_ns"] < end))
        res[f"model_{i}"] = describe(fr, book, cut, args.horizon, tok.tick)
    (args.out / "diag.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
