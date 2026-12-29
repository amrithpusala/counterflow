# Counterflow

A decoder-only transformer trained from scratch that generates L2 order book event streams,
used as a counterfactual market simulator. It trains on books recorded by [TickVault](../tickvault). Standards and goals are in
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

## Serving and impact (CPU)

```sh
uv run python scripts/make_tiny_run.py /tmp/tiny        # random tiny model + example request
CF_RUN_DIR=/tmp/tiny uv run uvicorn counterflow.serve.app:app --port 8000
curl -s -X POST localhost:8000/simulate -H 'content-type: application/json' -d @/tmp/tiny/request.json

uv run python scripts/impact.py --data $DATA --run runs/phase2 --report reports/impact-phase2
uv run python scripts/check_fidelity.py                 # CI gate on reports/ (--update to re-baseline)
```

`POST /simulate` takes a book snapshot (plus optional recent updates) and an optional buy or
sell order, and returns paired with- and without-order paths, fills and impact, under the full
book mask. Docker: `Dockerfile`. Modal: `docs/deploy-modal.md`. Tracing: OpenTelemetry via the
standard `OTEL_*` variables. Decisions and roadmap: `docs/decisions.md`.

## What is where

- `src/counterflow/io/segment.py`: TickVault segment reader (CRC32C framing, event codec v1)
- `src/counterflow/book.py`: L2 book replay; derives ADD/INC/DEC/DEL from absolute sizes
- `src/counterflow/tokenizer.py`: 6 tokens per event, plus the book-aware decoder (`Simulator`)
- `src/counterflow/hawkes.py`: Hawkes baseline
- `src/counterflow/model.py`: EventGPT, 3.4M params (RoPE, sliding-window KV cache)
- `src/counterflow/generate.py`: grammar-masked sampling, decoded against a live book
- `src/counterflow/rollout.py`, `serve/`: paired counterfactual rollouts and the FastAPI service
- `src/counterflow/impact.py`, `fidelity.py`: square-root-law harness and the CI regression gate
- `src/counterflow/metrics.py`: spread, returns, inter-arrival, order size, volatility clustering
