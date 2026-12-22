"""Autoregressive generation of event streams from EventGPT, decoded against a live book."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch

from counterflow.book import Book
from counterflow.model import EventGPT, conditional_masks, field_mask
from counterflow.tokenizer import Simulator, Tokenizer


@dataclass
class GenResult:
    sims: list[Simulator]
    tokens: list[np.ndarray]
    seconds: float
    steps: int


@torch.no_grad()
def generate(model: EventGPT, tok: Tokenizer, prompt: np.ndarray, book: Book, start_ts: int,
             horizon_ns: int, n_streams: int, seed: int, temperature: float = 1.0,
             max_tokens: int = 2_000_000, log_every_s: float = 60.0) -> GenResult:
    """Run n_streams independent continuations of `prompt` (event-aligned tokens) until each
    stream's simulated time passes start_ts + horizon_ns (or max_tokens)."""
    tpe = tok.tokens_per_event
    assert len(prompt) % tpe == 0 and model.c.tokens_per_event == tpe
    assert model.c.vocab_size == tok.layout.vocab_size
    dev = next(model.parameters()).device
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    mask = field_mask(tok.layout, dev)
    cond = conditional_masks(tok.layout, dev)
    sims = [Simulator(tok, copy.deepcopy(book), start_ts, seed=seed + i) for i in range(
        n_streams)]
    caches: list[dict[str, torch.Tensor]] = [{} for _ in model.blocks]
    p = torch.from_numpy(prompt[-model.c.ctx :]).to(dev)
    logits = None
    for i, t in enumerate(p):  # prime the cache; prompt starts at field 0
        logits = model.step(t.expand(n_streams), i % tpe, caches)
    assert logits is not None
    out = [[] for _ in range(n_streams)]  # type: list[list[np.ndarray]]
    done = np.zeros(n_streams, dtype=bool)
    end = start_ts + horizon_ns
    buf: list[torch.Tensor] = []
    t0 = last_log = time.time()
    steps = 0
    field = 0  # prompt is event-aligned, so the next token is field 0
    while not done.all() and steps < max_tokens:
        m = mask[field]
        if field in cond:  # range depends on the previous token
            cls, cm = cond[field]
            m = m + cm[cls[buf[-1]]]
        probs = torch.softmax(logits / temperature + m, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=g)[:, 0]
        buf.append(nxt)
        logits = model.step(nxt, field, caches)
        field = (field + 1) % tpe
        steps += 1
        if field == 0 and len(buf) >= 120 * tpe:  # decode every 120 events
            _flush(buf, sims, out, done, end, tpe)
            buf = []
            if time.time() - last_log > log_every_s:
                last_log = time.time()
                prog = min((s.ts - start_ts) / horizon_ns for s in sims)
                print(f"  gen {steps:,} tokens, {steps / (last_log - t0):.0f} tok/s, "
                      f"slowest stream at {prog:.0%}", flush=True)
    if buf:
        _flush(buf, sims, out, done, end, tpe)
    return GenResult(sims, [np.concatenate(o) if o else np.empty(0, np.int64) for o in out],
                     time.time() - t0, steps)


def _flush(buf: list[torch.Tensor], sims: list[Simulator], out: list[list[np.ndarray]],
           done: np.ndarray, end: int, tpe: int) -> None:
    arr = torch.stack(buf, dim=1).cpu().numpy()  # (B, T)
    for b, sim in enumerate(sims):
        if done[b]:
            continue
        ev = arr[b].reshape(-1, tpe)
        for k, row in enumerate(ev):
            sim.step(row)
            if sim.ts >= end:
                done[b] = True
                ev = ev[: k + 1]
                break
        out[b].append(ev.reshape(-1))


def decode_tokens(tok: Tokenizer, tokens: np.ndarray, book: Book, start_ts: int,
                  horizon_ns: int, seed: int) -> Simulator:
    """Decode a finished token stream (e.g. from the Hawkes baseline)."""
    sim = Simulator(tok, copy.deepcopy(book), start_ts, seed=seed)
    end = start_ts + horizon_ns
    for row in tokens.reshape(-1, tok.tokens_per_event):
        sim.step(row)
        if sim.ts >= end:
            break
    return sim
