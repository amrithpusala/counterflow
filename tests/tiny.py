"""A tiny randomly initialized EventGPT and a tokenizer fitted on a synthetic stream (CPU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from synth import random_stream

from counterflow.book import Book, book_at, replay
from counterflow.model import EventGPT, config_for
from counterflow.tokenizer import Tokenizer

CPU = torch.device("cpu")


@dataclass
class Tiny:
    events: pl.DataFrame
    tok: Tokenizer
    model: EventGPT
    book: Book
    start_ts: int
    prompt: np.ndarray


def tiny(layout: str = "touch_dt", seed: int = 6) -> Tiny:
    ev = random_stream(n_msgs=200, seed=seed)
    f = replay(ev).frame
    tok = Tokenizer.fit(f, layout)
    torch.manual_seed(0)
    m = EventGPT(config_for(tok.layout, ctx=60, d_model=32, n_layers=1, n_heads=2,
                            d_ff=64)).to(CPU).eval()
    ts = int(f["ts_ns"][-1])
    return Tiny(ev, tok, m, book_at(ev, ts + 1), ts, tok.encode(f)[-m.c.ctx :])


def save_run(t: Tiny, out: Path) -> Path:
    """A run directory (tokenizer.json + model.pt) like scripts/train.py writes."""
    out.mkdir(parents=True, exist_ok=True)
    t.tok.save(out / "tokenizer.json")
    torch.save({"config": t.model.c.to_dict(), "state": t.model.state_dict(), "step": 0,
                "val_loss": float("nan")}, out / "model.pt")
    return out
