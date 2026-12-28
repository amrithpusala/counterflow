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

import numpy as np
import torch
import torch.nn.functional as F
import wandb

from counterflow.data import load_events, split_by_minutes
from counterflow.hawkes import HawkesBaseline
from counterflow.masks import EventMasks, allowed_matrix, event_masks
from counterflow.model import EventGPT, config_for
from counterflow.tokenizer import (
    LAYOUTS,
    N_ACTIVITY,
    N_SPREAD,
    Layout,
    Tokenizer,
    activity_per_event,
)

PARTS = {"train": (0, 24), "fit": (0, 22), "val": (22, 24), "test": (24, 30)}


def batches(tokens: torch.Tensor, ctx: int, bsz: int, tpe: int,
            gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    n_events = (len(tokens) - ctx - 1) // tpe
    starts = torch.randint(0, n_events, (bsz,), generator=gen) * tpe
    return torch.stack([tokens[s : s + ctx + 1] for s in starts.tolist()]), starts


def windows(x: torch.Tensor | None, starts: torch.Tensor, ctx: int) -> torch.Tensor | None:
    """Per-token inputs (spread or activity feature) aligned with the input tokens of a batch."""
    if x is None:
        return None
    return torch.stack([x[s : s + ctx] for s in starts.tolist()])


def loss_fn(logits: torch.Tensor, tgt: torch.Tensor, starts: torch.Tensor,
            em: EventMasks | None, lay: Layout, reduction: str = "mean") -> torch.Tensor:
    """Cross entropy; with masks, each constrained level/dt target's softmax only runs over
    the tokens the book mask allows (the same support as at generation)."""
    if em is not None:
        tpe = lay.tokens_per_event
        pos = starts[:, None] + 1 + torch.arange(tgt.shape[1])[None, :]  # absolute token idx
        allowed = allowed_matrix(em, (pos // tpe).flatten(), (pos % tpe).flatten(), lay,
                                 logits.shape[-1]).to(logits.device)
        logits = logits.flatten(0, 1).masked_fill(~allowed, float("-inf"))
    else:
        logits = logits.flatten(0, 1)
    return F.cross_entropy(logits, tgt.flatten(), reduction=reduction)


@torch.no_grad()
def evaluate(model: EventGPT, tokens: torch.Tensor, fields: tuple[str, ...],
             dev: torch.device, em: EventMasks | None = None,
             lay: Layout | None = None, spread: torch.Tensor | None = None,
             activity: torch.Tensor | None = None) -> dict:
    """Mean loss (nats/token) over non-overlapping windows, overall and per field, plus bits
    per event (the sum of per-field losses / ln 2), which is comparable across layouts."""
    ctx = model.c.ctx
    tpe = len(fields)
    model.eval()
    n = (len(tokens) - 1) // ctx
    win = torch.stack([tokens[i * ctx : i * ctx + ctx + 1] for i in range(n)])
    tot = torch.zeros(tpe)
    raw = torch.zeros(tpe)
    cnt = torch.zeros(tpe)
    hit = torch.zeros(tpe)
    for i in range(0, n, 32):
        b = win[i : i + 32].to(dev)
        st = torch.arange(i, min(i + 32, n)) * ctx
        sp, ac = windows(spread, st, ctx), windows(activity, st, ctx)
        logits = model(b[:, :-1], spread=None if sp is None else sp.to(dev),
                       activity=None if ac is None else ac.to(dev))
        tgt = b[:, 1:]
        plain = F.cross_entropy(logits.flatten(0, 1), tgt.flatten(), reduction="none")
        if em is not None and lay is not None:
            starts = torch.arange(i, min(i + 32, n)) * ctx
            loss = loss_fn(logits, tgt, starts, em, lay, reduction="none")
        else:
            loss = plain
        field = (torch.arange(1, ctx + 1, device=dev) % tpe).expand_as(tgt)
        ok = (logits.argmax(-1) == tgt).float()
        for f in range(tpe):
            m = (field == f).flatten()
            tot[f] += loss[m].sum().cpu()
            raw[f] += plain[m].sum().cpu()
            cnt[f] += m.sum().cpu()
            hit[f] += ok.flatten()[m].sum().cpu()
    model.train()
    out = {"loss": float(tot.sum() / cnt.sum())}
    for f, name in enumerate(fields):
        out[f"loss/{name}"] = float(tot[f] / cnt[f])
        out[f"acc/{name}"] = float(hit[f] / cnt[f])
    out["bits_per_event"] = sum(out[f"loss/{n}"] for n in fields) / math.log(2)
    # without the book mask (equal to the above when training is unmasked)
    out["bits_per_event_unmasked"] = float((raw / cnt).sum()) / math.log(2)
    for f, name in enumerate(fields):
        out[f"loss_unmasked/{name}"] = float(raw[f] / cnt[f])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True,
                    help="one or more data directories, merged in exchange time")
    ap.add_argument("--exchange", default="coinbase")
    ap.add_argument("--symbol", default="BTC-USD")
    ap.add_argument("--out", type=Path, default=Path("runs/phase1"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout", choices=sorted(LAYOUTS), default=None,
                    help="default: the --init run's layout, else touch_dt. A different layout "
                         "than --init's keeps its bins but refits Hawkes and the masks")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx-events", type=int, default=170)
    ap.add_argument("--parts", type=json.loads, default=PARTS,
                    help='JSON minutes, e.g. {"train":[0,360],"fit":[0,360],"val":[360,390]}')
    ap.add_argument("--mask-loss", choices=["none", "levels"], default="levels",
                    help="levels: INC/DEC/DEL level targets (and the dt they imply) are "
                         "scored only over levels that exist in the real book")
    ap.add_argument("--spread-feature", action="store_true",
                    help="give the model the reference spread bucket of every event")
    ap.add_argument("--activity-feature", action="store_true",
                    help="give the model the trailing events-per-message bucket of every event")
    ap.add_argument("--init", type=Path, default=None,
                    help="warm start from this run's model.pt (new embeddings start at 0) "
                         "and reuse its tokenizer, Hawkes fit and masks")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    t = time.time()
    split = split_by_minutes(load_events(args.data, args.exchange, args.symbol), args.parts)
    train = split.frame("train")
    relayout = False
    if args.init:
        tok = Tokenizer.load(args.init / "tokenizer.json")
        if args.layout is not None and args.layout != tok.layout.name:  # same bins, new layout
            tok = Tokenizer(LAYOUTS[args.layout], tok.tick, tok.size_edges, tok.dt_edges,
                            tok.reservoirs)
            relayout = True
    else:
        tok = Tokenizer.fit(train, args.layout or "touch_dt", seed=args.seed)
    lay = tok.layout
    tok.save(args.out / "tokenizer.json")
    print(f"replay + tokenizer: {time.time() - t:.1f}s, tick={tok.tick}, layout={lay.name}, "
          f"vocab={lay.vocab_size}")

    if args.init and not relayout:  # same data and tokenizer: the Hawkes fit is unchanged
        with open(args.init / "hawkes.pkl", "rb") as fr:
            hk_d = pickle.load(fr)
        hk = HawkesBaseline(hk_d["params"], hk_d["group_sizes"], hk_d["marks"], tok.dt_bin, lay)
    else:
        hk = HawkesBaseline.fit_tokens(tok.encode(train), train["ts_ns"].to_numpy(),
                                       tok.dt_bin, lay)
        hk_d = {"params": hk.params, "group_sizes": hk.group_sizes, "marks": hk.marks,
                "layout": lay.name}
    with open(args.out / "hawkes.pkl", "wb") as fh:
        pickle.dump(hk_d, fh)
    print(f"hawkes: {hk.params} branching={hk.params.branching:.3g}")

    fit_tok = torch.from_numpy(tok.encode(split.frame("fit")))
    vf = split.frame("val")
    val_tok = torch.from_numpy(tok.encode(vf, prev_ts=int(split.frame("fit")["ts_ns"][-1])))
    fit_sp = val_sp = None
    if args.spread_feature:
        assert lay.dt_pos == 0, "the spread feature needs a dt-first layout"
        fit_sp = torch.from_numpy(tok.encode_spread(split.frame("fit")))
        val_sp = torch.from_numpy(tok.encode_spread(vf))
    fit_ac = val_ac = None
    if args.activity_feature:  # over fit + val, so val's first messages have their history
        assert lay.dt_pos == 0, "the activity feature needs a dt-first layout"
        ts = np.concatenate([split.frame("fit")["ts_ns"].to_numpy(), vf["ts_ns"].to_numpy()])
        a = np.repeat(activity_per_event(ts), lay.tokens_per_event)
        fit_ac = torch.from_numpy(a[: len(fit_tok)])
        val_ac = torch.from_numpy(a[len(fit_tok) :])
        assert len(val_ac) == len(val_tok)
    counts = {k: split.frame(k).height for k in args.parts}
    fit_em = val_em = None
    if args.mask_loss != "none":
        t = time.time()
        ff = split.frame("fit")
        saved = args.init / "masks_fit.npz" if args.init and not relayout else None
        if saved is not None and saved.exists():  # same fit window and tokenizer
            fit_em = EventMasks.load(str(saved))
            assert len(fit_em.row) * lay.tokens_per_event == len(fit_tok), "fit window changed"
        else:
            fit_em = event_masks(tok, ff, fit_tok.numpy(),
                                 split.book_at(int(ff["ts_ns"][0])), args.mask_loss,
                                 events=split.events)
        val_em = event_masks(tok, vf, val_tok.numpy(), split.book_at(int(vf["ts_ns"][0])),
                             args.mask_loss, events=split.events)
        for name, em in (("fit", fit_em), ("val", val_em)):
            bad = sum(em.violations.values())
            print(f"masks {name}: {int((em.row >= 0).sum()):,} constrained events, "
                  f"violations {em.violations}, resyncs {em.resyncs}", flush=True)
            if bad:
                raise SystemExit(f"real tokens outside the {args.mask_loss} mask: refusing to "
                                 "train with an infinite loss")
        fit_em.save(str(args.out / "masks_fit.npz"))
        print(f"masks: {time.time() - t:.0f}s")
    print(f"events: {counts}; tokens fit={len(fit_tok)} val={len(val_tok)}")

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = config_for(lay, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                     d_ff=4 * args.d_model, ctx=args.ctx_events * lay.tokens_per_event,
                     n_spread=N_SPREAD if args.spread_feature else 0,
                     n_activity=N_ACTIVITY if args.activity_feature else 0)
    model = EventGPT(cfg)
    if args.init:
        ck = torch.load(args.init / "model.pt", map_location="cpu")
        missing, unexpected = model.load_state_dict(ck["state"], strict=False)
        assert not unexpected and all(k.startswith(("spread.", "activity.")) for k in missing), (
            missing)
        print(f"warm start from {args.init} (step {ck['step']}), new: {missing}")
    model = model.to(dev)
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
                             "events": counts, "data": [str(d) for d in args.data]})
    gen = torch.Generator().manual_seed(args.seed)
    best = float("inf")
    history = []
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, val_tok, lay.fields, dev, val_em, lay, val_sp, val_ac)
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
                  + f" (unmasked {ev['bits_per_event_unmasked']:.2f})"
                  + f" [{ev['elapsed_s']:.0f}s]{mark}", flush=True)
        if step == args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        b, starts = batches(fit_tok, cfg.ctx, args.batch, lay.tokens_per_event, gen)
        b = b.to(dev)
        sp, ac = windows(fit_sp, starts, cfg.ctx), windows(fit_ac, starts, cfg.ctx)
        logits = model(b[:, :-1], spread=None if sp is None else sp.to(dev),
                       activity=None if ac is None else ac.to(dev))
        loss = loss_fn(logits, b[:, 1:], starts, fit_em, lay)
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
