"""Phase 1: fit the tokenizer and Hawkes baseline, train the tiny transformer on MPS.

uv run python scripts/train.py --data ~/counterflow-data/run-2026-12-21 --out runs/phase1

Split (minutes from the first replayed event): tokenizer and Hawkes fit on [0, 24),
the model trains on [0, 22) and picks its checkpoint on [22, 24); [24, 30) is held out
for scripts/evaluate.py and touches no choice made here.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import wandb

from counterflow.data import load_events, split_by_minutes
from counterflow.hawkes import HawkesBaseline
from counterflow.model import EventGPT, config_for
from counterflow.tokenizer import LAYOUTS, Tokenizer

PARTS = {"train": (0, 24), "fit": (0, 22), "val": (22, 24), "test": (24, 30)}


def batches(tokens: torch.Tensor, ctx: int, bsz: int, tpe: int,
            gen: torch.Generator) -> torch.Tensor:
    n_events = (len(tokens) - ctx - 1) // tpe
    starts = torch.randint(0, n_events, (bsz,), generator=gen) * tpe
    return torch.stack([tokens[s : s + ctx + 1] for s in starts.tolist()])


@torch.no_grad()
def evaluate(model: EventGPT, tokens: torch.Tensor, fields: tuple[str, ...],
             dev: torch.device) -> dict:
    """Mean loss (nats/token) over non-overlapping windows, overall and per field, plus bits
    per event (the sum of per-field losses / ln 2), which is comparable across layouts."""
    ctx = model.c.ctx
    tpe = len(fields)
    model.eval()
    n = (len(tokens) - 1) // ctx
    win = torch.stack([tokens[i * ctx : i * ctx + ctx + 1] for i in range(n)])
    tot = torch.zeros(tpe)
    cnt = torch.zeros(tpe)
    hit = torch.zeros(tpe)
    for i in range(0, n, 32):
        b = win[i : i + 32].to(dev)
        logits = model(b[:, :-1])
        tgt = b[:, 1:]
        loss = F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), reduction="none")
        field = (torch.arange(1, ctx + 1, device=dev) % tpe).expand_as(tgt)
        ok = (logits.argmax(-1) == tgt).float()
        for f in range(tpe):
            m = (field == f).flatten()
            tot[f] += loss[m].sum().cpu()
            cnt[f] += m.sum().cpu()
            hit[f] += ok.flatten()[m].sum().cpu()
    model.train()
    out = {"loss": float(tot.sum() / cnt.sum())}
    for f, name in enumerate(fields):
        out[f"loss/{name}"] = float(tot[f] / cnt[f])
        out[f"acc/{name}"] = float(hit[f] / cnt[f])
    out["bits_per_event"] = sum(out[f"loss/{n}"] for n in fields) / math.log(2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--exchange", default="coinbase")
    ap.add_argument("--symbol", default="BTC-USD")
    ap.add_argument("--out", type=Path, default=Path("runs/phase1"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout", choices=sorted(LAYOUTS), default="touch")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx-events", type=int, default=170)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    t = time.time()
    split = split_by_minutes(load_events(args.data, args.exchange, args.symbol), PARTS)
    train = split.frame("train")
    tok = Tokenizer.fit(train, args.layout, seed=args.seed)
    lay = tok.layout
    tok.save(args.out / "tokenizer.json")
    print(f"replay + tokenizer: {time.time() - t:.1f}s, tick={tok.tick}, layout={lay.name}, "
          f"vocab={lay.vocab_size}")

    hk = HawkesBaseline.fit_tokens(tok.encode(train), train["ts_ns"].to_numpy(), tok.dt_bin,
                                   lay)
    with open(args.out / "hawkes.pkl", "wb") as fh:
        pickle.dump({"params": hk.params, "group_sizes": hk.group_sizes, "marks": hk.marks,
                     "layout": lay.name}, fh)
    print(f"hawkes: {hk.params} branching={hk.params.branching:.3g}")

    fit_tok = torch.from_numpy(tok.encode(split.frame("fit")))
    vf = split.frame("val")
    val_tok = torch.from_numpy(tok.encode(vf, prev_ts=int(split.frame("fit")["ts_ns"][-1])))
    counts = {k: split.frame(k).height for k in PARTS}
    print(f"events: {counts}; tokens fit={len(fit_tok)} val={len(val_tok)}")

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = config_for(lay, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                     d_ff=4 * args.d_model, ctx=args.ctx_events * lay.tokens_per_event)
    model = EventGPT(cfg).to(dev)
    print(f"model: {model.n_params():,} params on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    warm = 50

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / warm
        p = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    run = wandb.init(project="counterflow", mode="offline", dir=str(args.out),
                     config={**vars(args), **cfg.to_dict(), "params": model.n_params(),
                             "events": counts, "data": str(args.data)})
    gen = torch.Generator().manual_seed(args.seed)
    best = float("inf")
    history = []
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, val_tok, lay.fields, dev)
            ev["step"] = step
            ev["elapsed_s"] = time.time() - t0
            history.append(ev)
            run.log({f"val/{k}": v for k, v in ev.items() if k != "step"}, step=step)
            mark = ""
            if ev["loss"] < best:
                best = ev["loss"]
                torch.save({"config": cfg.to_dict(), "state": model.state_dict(), "step": step,
                            "val_loss": best}, args.out / "model.pt")
                mark = " *"
            print(f"step {step:5d} val {ev['loss']:.4f} "
                  + " ".join(f"{f}={ev[f'loss/{f}']:.3f}" for f in lay.fields)
                  + f" bits/event={ev['bits_per_event']:.2f}"
                  + f" [{ev['elapsed_s']:.0f}s]{mark}", flush=True)
        if step == args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        b = batches(fit_tok, cfg.ctx, args.batch, lay.tokens_per_event, gen).to(dev)
        loss = F.cross_entropy(model(b[:, :-1]).flatten(0, 1), b[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            run.log({"train/loss": loss.item(), "lr": lr_at(step)}, step=step)
        if step % 50 == 0:
            print(f"step {step:5d} train {loss.item():.4f}", flush=True)
    secs = time.time() - t0
    summary = {"params": model.n_params(), "steps": args.steps, "train_seconds": secs,
               "tokens_per_second": args.steps * args.batch * cfg.ctx / secs,
               "best_val_loss": best, "history": history, "events": counts,
               "hawkes": vars(hk.params) | {"branching": hk.params.branching}}
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    run.finish()


if __name__ == "__main__":
    main()
