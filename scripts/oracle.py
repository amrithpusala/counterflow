"""Tokenizer ceiling: decode the *real* held-out tokens from the real book and compare.

uv run python scripts/oracle.py --data ~/counterflow-data/run-2026-12-21

For each layout: fit on [0, 24) min, encode [24, 30), decode through the Simulator starting
from the real book at minute 24, and compare the best bid and ask at every message end with
the real stream. Lossless prices should match on 100% of messages. Then check the book mask
is sound: no real event (in canonical order) falls outside the full generation mask.
Exit 1 if any layout fails either check.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from counterflow.book import replay
from counterflow.data import load_events, split_by_minutes
from counterflow.generate import decode_tokens
from counterflow.masks import event_masks
from counterflow.tokenizer import LAYOUTS, Tokenizer

PARTS = {"train": (0, 24), "test": (24, 30)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True,
                    help="one or more data directories, merged in exchange time")
    ap.add_argument("--exchange", default="coinbase")
    ap.add_argument("--symbol", default="BTC-USD")
    ap.add_argument("--layouts", nargs="+", default=sorted(LAYOUTS))
    args = ap.parse_args()
    split = split_by_minutes(load_events(args.data, args.exchange, args.symbol), PARTS)
    train, test = split.frame("train"), split.frame("test")
    cut, end = split.boundaries["test"]
    start_ts = int(train["ts_ns"][-1])
    book = split.book_at(cut)
    real = split.replay.states.filter((pl.col("ts_ns") >= cut) & (pl.col("ts_ns") < end))
    # messages made only of no-op events produce no tokens, so they have no decoded twin
    real = real.filter(pl.col("ts_ns").is_in(test["ts_ns"].unique().implode()))
    rsp = (real["best_ask"] - real["best_bid"]).to_numpy()
    failed = False
    for name in args.layouts:
        tok = Tokenizer.fit(train, name)
        toks = tok.encode(test, prev_ts=start_ts)
        sim = decode_tokens(tok, toks, book, start_ts, 10**15, seed=0, mask="full")
        got = replay(sim.events()).states[1:]  # first state is the starting snapshot
        n = min(got.height, real.height)
        same = (got["best_bid"][:n] == real["best_bid"][:n]) & (
            got["best_ask"][:n] == real["best_ask"][:n])
        frac = float(same.to_numpy().mean()) if n else 0.0
        gsp = (got["best_ask"] - got["best_bid"]).to_numpy()
        tpe = tok.tokens_per_event
        print(f"{name:10s} tokens/event={tpe} vocab={tok.layout.vocab_size} "
              f"events={test.height} tokens={len(toks):,}")
        print(f"  messages real={real.height} decoded={got.height} "
              f"top-of-book identical={frac:.4%}")
        q = [0.5, 0.9, 0.99]
        print(f"  spread ticks p50/p90/p99 real={np.quantile(rsp, q) / tok.tick} "
              f"decoded={np.quantile(gsp, q) / tok.tick}")
        print(f"  repairs {sim.stats}")
        if name.startswith("touch"):
            lay = tok.layout
            lvl = toks.reshape(-1, tpe)[:, lay.level_pos[0]]
            print(f"  single-token level (offset in [{lay.EXACT_LO}, {lay.EXACT_HI}]): "  # type: ignore[attr-defined]
                  f"{np.mean(lvl < lay.coarse0):.2%} of events")  # type: ignore[attr-defined]
        t = time.time()
        em = event_masks(tok, test, toks, book, "full", events=split.events)
        print(f"  full mask on real events: {int((em.row >= 0).sum()):,} constrained, "
              f"violations {em.violations}, resyncs {em.resyncs} ({time.time() - t:.0f}s)")
        print(f"  invalid events/states decoding real tokens: {sim.stats.invalid()}")
        if (got.height != real.height or frac < 1.0 or any(em.violations.values())
                or sim.stats.invalid()):
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
