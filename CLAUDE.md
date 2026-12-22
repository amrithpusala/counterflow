# Counterflow

A GPT-style transformer that generates realistic L2 order book event streams, used as a
counterfactual market simulator. Training data comes from TickVault (sibling repo `~/tickvault`),
which records live Kraken, OKX and Coinbase books into crash-safe segment files.

## Goals (measurable; every number must be reproducible from a script in `scripts/`)
- Reader: counts identical to `tv-inspect` on every segment (`scripts/verify_reader.py`, 0 mismatches)
- Tokenizer: decoding the real held-out tokens reproduces the real top of book at every message end
  (the "tokenizer ceiling" row of the eval). The model can't beat its own encoding
- Model vs Hawkes vs real on 5 metrics (spread, 1 s returns, message inter-arrival, order size,
  volatility clustering), with Wasserstein-1 and KS, next to a real-vs-real noise floor
- Phase 1: a ~2-5M param model on Apple MPS, $0, end to end. Later phases scale up on a real GPU

## Toolchain
- Python 3.12, uv (`uv sync`, `uv run ...`); dependencies are pinned in `uv.lock`
- PyTorch (MPS locally, CPU in CI), Polars, NumPy/SciPy, W&B in offline mode
- pytest, ruff (lint + import order), mypy

## Data
- Read-only input: TickVault event segments. Never write into `~/tickvault` or its `data/`.
  Copies and new recordings live under `~/counterflow-data/`
- Segment format: `~/tickvault/apps/tv-recorder/include/tv/recorder/segment.hpp`; event codec v1:
  `~/tickvault/libs/tv-core/include/tv/core/codec.hpp`. If either changes, the reader must fail
  loudly (version and magic checks), not guess
- Splits are by exchange time, never shuffled. The held-out window makes no choice: not
  checkpoints, tokenizer edges or hyperparameters

## Layout
- `src/counterflow/io/segment.py`  TickVault segment reader (CRC32C, codec v1)
- `src/counterflow/book.py`        L2 book replay, event types, reference states
- `src/counterflow/tokenizer.py`   6-token event encoding and the book-aware `Simulator` (docs/tokenizer.md)
- `src/counterflow/hawkes.py`      Hawkes baseline (message arrivals + i.i.d. train marks)
- `src/counterflow/model.py`       EventGPT (RoPE, field embeddings, sliding-window KV cache)
- `src/counterflow/generate.py`    grammar-masked sampling, decoded online
- `src/counterflow/metrics.py`     the 5 metrics, Wasserstein-1 and KS
- `scripts/`                       verify_reader, train, evaluate
- `reports/`                       committed results (numbers and plots) per phase

## Engineering standards
- Prices and sizes are int64 fixed-point at 1e-8 (TickVault's `kScale`) through replay,
  tokenization and decoding. Convert to float only inside metrics
- Real and generated streams go through the same replay and metric code. No metric reads model
  tokens directly
- Every module has pytest tests. Parsers get malformed-input tests, and the tokenizer gets
  round-trip tests. CI uses synthetic fixtures only (no real data in the repo)
- Report real numbers, including bad ones. Every repair the decoder makes to a generated stream
  (`SimStats`) is counted and reported, never hidden
- ruff, mypy and pytest must pass before a commit
- Small commits, one logical change each, with clear messages
