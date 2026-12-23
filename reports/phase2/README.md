# Phase 2: Coinbase BTC-USD, 8-hour recording, masked training

**Result:** the masked loss with the full book mask fixed the drain and gives 0 invalid book states. The spread is still broken: KS 0.99, and the generated median is 3,934 ticks against a real median of 1.

## Data and split
- Recording: 108 segments, 4.39 GB, 0 reader mismatches against `tv-inspect` (`verify_reader.txt`, `tv-inspect.txt`).
- Coinbase BTC-USD covers 479 minutes, split by exchange time:
  - fit: minutes 0–360
  - val: minutes 360–390
  - held-out windows: minutes 390, 420 and 450
- Each window evaluates its first 6 minutes with 2 streams per model, pooled. Generating a full 30-minute window takes 3–5 h per model on MPS.

## Encoding A/B (`training.md`)
Both runs use the same 3.4M model, 2,000 steps and the unmasked loss.

| layout | val bits/event |
|---|---|
| `mid_block` | 14.66 |
| `touch_dt` | 14.04 |

- `touch_dt` is better by 0.6 bits/event.
- `touch_dt` is the touch-relative layout with dt first and merged type+side.
- The `mid_block` run is also the Phase 1 baseline rerun on 8 h of data.

## ~9M model
- 9.4M params, `touch_dt`, masked loss, 6,000 steps (not the planned 10k), 3.0 h on MPS.
- Val loss: 9.82 bits/event masked, 13.08 unmasked.
- The mask rejected 0 of the real fit events.

## Eval (`tables.md`, KS; full mask on both models)

| source | spread | returns | inter-arrival | vol clust. | invalid | DEL/ADD | DELs at touch |
|---|---|---|---|---|---|---|---|
| noise floor | 0.011 | 0.078 | 0.016 | 0.293 | — | — | — |
| Hawkes | 0.988 | 0.318 | 0.331 | 0.882 | 89,338 | 1.01 | 3.4% |
| Phase 2, 9.4M | 0.990 | 0.266 | 0.063 | 0.703 | 0 | 1.00 | 1.6% |
| Phase 1 rerun, 3.4M | 0.980 | 0.362 | 0.077 | 0.984 | 0 | 1.11 | 10.1% |
| real | — | — | — | — | 0 | 1.00 | 1.0% |

## What improved
- **Drain fixed:** DELs at touch fall from 10.1% (Phase 1 rerun) to 1.6%, against 1.0% real. DEL/ADD is 1.00.
- **Returns:** best of all sources so far, KS 0.266.
- **Volatility clustering:** ACF gap 0.056, equal to the noise floor.
- **Mask is plain masking:** with dt first, the mask never forced a dt value (0 forced events). The dt-after-level rerun forced 4,065.

## Still bad
- **Spread:** KS 0.99 for every generator. The book still thins out, so the gap between the bests stays wide.
- **Event count:** 163k events per stream, against 93k real (1.75×). Messages are too long, though inter-arrival is close (KS 0.063).
- **Speed:** generation ran at 245 steps/s (one token per stream per step). A 6-minute window with 2 streams took 56 min; all three took 2.8 h.

## Next
Give the model book-state features (depth at the touch, spread) as an input so it can learn to refill the touch.
