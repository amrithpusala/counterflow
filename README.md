# Counterflow

A GPT-style transformer that generates L2 order book event streams, used as a counterfactual
market simulator. It trains on books recorded by [TickVault](../tickvault). Standards and goals are in
`CLAUDE.md`, the token vocabulary is in `docs/tokenizer.md`, and results are in `reports/`.

## Setup

```sh
uv sync                     # Python 3.12, torch (MPS on macOS, CPU wheels on Linux), polars, wandb
uv run pytest               # unit tests, synthetic fixtures only
uv run ruff check . && uv run mypy
```

## Pipeline

```sh
DATA=~/counterflow-data/run-2026-12-21     # a copy of a TickVault data dir (events/ + raw/)

# 1. reader: every segment's counts must match tv-inspect
uv run python scripts/verify_reader.py $DATA

# 2. fit tokenizer + Hawkes on minutes [0, 24), train the model on [0, 22), pick checkpoint on [22, 24)
uv run python scripts/train.py --data $DATA --out runs/phase1 --steps 1200

# 3. real held-out [24, 30) vs model vs Hawkes on 5 metrics (W1 + KS), plots in reports/phase1/
uv run python scripts/evaluate.py --data $DATA --run runs/phase1 --report reports/phase1
```

W&B runs in offline mode under `runs/<name>/wandb/`. Run `wandb sync` on one to upload it.

## What is where

- `src/counterflow/io/segment.py`: TickVault segment reader (CRC32C framing, event codec v1)
- `src/counterflow/book.py`: L2 book replay; derives ADD/INC/DEC/DEL from absolute sizes
- `src/counterflow/tokenizer.py`: 6 tokens per event, plus the book-aware decoder (`Simulator`)
- `src/counterflow/hawkes.py`: Hawkes baseline
- `src/counterflow/model.py`: EventGPT, 3.4M params (RoPE, sliding-window KV cache)
- `src/counterflow/generate.py`: grammar-masked sampling, decoded against a live book
- `src/counterflow/metrics.py`: spread, returns, inter-arrival, order size, volatility clustering
