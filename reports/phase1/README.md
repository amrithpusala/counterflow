# Phase 1 results (2026-12-22)

**Verdict: the end-to-end pipeline works, and the model is not yet a usable simulator.** The
3.4M-param model matches message timing and order sizes. Its generated book collapses within
about a second (spread in the hundreds of ticks against a real 1 tick), which wrecks spread,
returns and volatility. The Hawkes baseline also fails on spread, less badly. The plumbing is
verified: the reader matches `tv-inspect` exactly, and the tokenizer is lossless (the "tokenizer
ceiling" row sits at or below the real-vs-real noise floor on every metric). The failure is in
the model, and the evidence below points at the cause.

Data: Coinbase BTC-USD, 30-minute TickVault recording of 2026-12-21 (`run-2026-12-21`, 664,133
events). Minutes 0–24 are train (tokenizer, Hawkes, model; the model checkpoint is picked on
minutes 22–24) and minutes 24–30 are held out (123,610 events). Numbers: `results.json` and
`tables.md`. Plots: `metrics.png`. Reproduce with the commands in the top-level README.

## Pipeline checks

- **Reader vs `tv-inspect`:** 12/12 segments match on records, events and span, with 0
  mismatches. Totals: 3,196,109 records and 224,082,776 bytes.
- **Tokenizer ceiling:** decoding the real held-out tokens from the real book reproduces the best
  bid and ask at every message end, matching all 6,734 messages exactly.
- **Model:** 3,378,176 params, 1,200 steps (batch 32 × 1,020 tokens) in 22.5 min on Apple MPS
  (29k tokens/s). Validation loss was 1.6226 nats/token and still falling at the last step, so
  the model is undertrained, not overfit.
- **Hawkes:** the fit degenerates to Poisson (μ = 18.66/s, branching ratio ≈ 0). Coinbase
  publishes on a fairly regular ~50 ms cadence (inter-arrival p10/p50/p90 = 31/50/77 ms), which
  is more regular than Poisson. A Hawkes process can only add clustering, so the MLE switches
  self-excitation off. Parameter recovery on synthetic Hawkes data works (tests), so this is the
  data, not the fit.

## The 5 metrics: KS statistic against the real held-out 6 minutes

0 means identical distributions, 1 means disjoint. For generated rows: mean ± std over 4
streams.

| source | spread | 1 s returns | inter-arrival | order size | 30 s realized vol |
|---|---|---|---|---|---|
| noise floor (real min 18–24) | 0.014 | 0.050 | 0.017 | 0.045 | 0.227 |
| tokenizer ceiling | 0.002 | 0.019 | 0.005 | 0.034 | 0.094 |
| **model** | 0.988 ± 0.003 | 0.410 ± 0.130 | **0.037 ± 0.006** | 0.069 ± 0.002 | 0.923 ± 0.133 |
| **Hawkes** | 0.982 ± 0.001 | **0.316 ± 0.017** | 0.349 ± 0.005 | **0.050 ± 0.001** | 0.998 ± 0.003 |

Wasserstein-1 divided by the real sample's std (`tables.md` also has W1 in raw units):

| source | spread | 1 s returns | inter-arrival | order size | 30 s realized vol |
|---|---|---|---|---|---|
| noise floor | 0.081 | 0.089 | 0.026 | 0.018 | 0.369 |
| tokenizer ceiling | 0.013 | 0.026 | 0.009 | 0.022 | 0.081 |
| model | 9,462 ± 5,156 | 583 ± 148 | **0.053 ± 0.010** | 0.044 ± 0.000 | 3,248 ± 575 |
| Hawkes | **226 ± 41** | **14.5 ± 4.8** | 0.910 ± 0.008 | **0.030 ± 0.002** | **89 ± 31** |

Medians, real vs generated:

- **Spread:** 1 tick real, 78,080 model (pooled), 856 Hawkes.
- **30 s realized vol:** 0.63 bp real, 522 bp model, 15.7 bp Hawkes.
- **Message inter-arrival:** 50.2 ms real, 50.5 ms model, 37.0 ms Hawkes.

**Volatility clustering:** the mean |ACF(|r|)| gap over lags 1–30 s is 0.064 (noise floor), 0.021
(ceiling), 0.118 ± 0.041 (model) and 0.075 ± 0.017 (Hawkes). Treat this metric as unreliable at
this window length: 6 minutes gives only 359 one-second returns, and the real ACF itself is small
(0.065, 0.068 and −0.028 at lags 1, 5 and 10). The large ACF values of the model and Hawkes come
from their collapsing books, not from realistic clustering. Phase 2 uses 30-minute windows.

**What the model gets right:**
- Message timing: KS 0.037, about 2× the noise floor, against Hawkes' 0.349.
- The event-type mix (ADD 42%, INC 4%, DEC 6%, DEL 47–48%, against real 45 / 4 / 6 / 45).
- Order sizes: KS 0.069.

**What it gets wrong:** everything that depends on *where* events land.

## Why the model's book collapses

A 30-second diagnostic run (2 streams) shows the spread at 45–333 ticks after 1 s and 88–19,320
ticks within 10–20 s. Real is 1 tick. Two causes, both visible in the decoder repair counts:

1. **Existing-level events miss their level.** 46,249 of the model's 81,247 events per stream
   (57%) are INC/DEC/DEL at a price with no level, so the decoder snaps them to the nearest
   level. INC/DEC/DEL make up about 58% of all events, so *nearly every* existing-level event
   the model emits misses. On the real tokens that happens to 1,226 of 123,610 events, all far
   from the touch.
   The model can't place prices exactly: `level_lo` (the tick inside a 256-tick block) has a
   validation loss of 4.90 nats, close to uniform (ln 256 = 5.55). A DEL meant for a deep ladder
   level that lands on a non-existent price gets snapped to whatever is nearest, and in a sparse
   book that is often a level at or near the touch.
2. **Net liquidity drain.** DEL is slightly over-produced (47–48% vs 44.7%) relative to ADD.
   Once the touch is gone, the reference mid jumps. Every later mid-relative event then lands
   somewhere else, and the error compounds. 17,592 events per stream arrived while one side of
   the book was empty.

The Hawkes baseline draws marks i.i.d. from train (so the right marginals with no book awareness).
It shows the same mechanism more slowly: 64,371 of its 116,758 events (again nearly every
INC/DEC/DEL) are snapped, and its spread reaches hundreds of ticks.

## Decoder repairs (mean per stream)

| source | events | snapped | add collisions | DEC clipped | uncrossed | one-sided |
|---|---|---|---|---|---|---|
| tokenizer ceiling | 123,610 | 1,226 | 22 | 867 | 0 | 0 |
| model | 81,247 | 46,249 | 166 | 2,204 | 8,040 | 17,592 |
| Hawkes | 116,758 | 64,371 | 277 | 3,389 | 635 | 0 |

The model emitted fewer events (81k vs 124k real) in the same 6 minutes: some of its decoded
events are skipped while a side is empty, and more of its messages are short.

## Costs

- Training: 22.5 min on MPS.
- Generation: 601,200 sampling steps × 4 streams in 39 min (257 steps/s; one step = one token per
  stream). Generation dominates, and it scales with tokens per event.

## Implications for Phase 2

- Price placement is the bottleneck, not timing or sizes. Measuring level from the touch (in
  progress on `phase2`) is the first try. The oracle shows it is lossless, but only 16.7% of
  events fall within its one-token range, so `level_lo` stays hard for deep-book events.
- An option to test if that isn't enough: let INC/DEC/DEL name an *existing* level
  (rank or pointer) instead of a price, so the model can't miss. Phase 1's rank experiment
  failed only because far ADD prices were then binned. With lossless ADD prices it is worth
  retrying.
- Longer windows (30 min) for volatility clustering, and more data (8-hour recording).
