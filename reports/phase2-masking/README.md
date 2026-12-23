# Phase 2, step 1: book-constrained decoding on the Phase 1 checkpoint

Same model as Phase 1: 3.4M params, mid_block layout, step 1200, no retraining. Same
held-out window (minutes 24–30 of the 2026-12-21 Coinbase BTC-USD run), 4 streams per row,
temperature 1.0. Full tables: [tables.md](tables.md). Reproduce:

    uv run python scripts/evaluate.py --data ~/counterflow-data/run-2026-12-21 \
        --run ~/counterflow/runs/phase1 --report reports/phase2-masking --streams 4 \
        --model-modes none levels
    uv run python scripts/evaluate.py ... --report reports/phase2-masking/full --model-modes full
    uv run python scripts/report.py --results reports/phase2-masking/full/results.json \
        reports/phase2-masking/results.json > reports/phase2-masking/tables.md
    uv run python scripts/oracle.py --data ~/counterflow-data/run-2026-12-21

Masks:
- **level mask:** an INC/DEC/DEL may only name a level that exists.
- **full mask:** adds that an ADD must sit at a free price strictly inside the opposite best,
  and a DEL may not remove a side's last level. Defined in `docs/tokenizer.md`.

## Results (mean ± std over 4 streams; KS, 0 = identical)

| source | spread | 1 s returns | inter-arrival | order size | vol | invalid | DEL/ADD | DELs at touch | steps/s |
|---|---|---|---|---|---|---|---|---|---|
| real vs real (noise floor) | 0.014 | 0.050 | 0.017 | 0.045 | 0.227 | 0 | 1.00 | 1.2% | — |
| Phase 1 model | 0.988 | 0.407 | 0.037 | 0.071 | 0.923 | ≥ 63,860 | 1.44 | 38.6% | 273 |
| + level mask | 0.987 | 0.408 | 0.150 | 0.112 | 0.986 | ≥ 84 | 1.52 | 17.7% | 221 |
| + full mask | 0.982 | 0.318 | 0.147 | 0.077 | 0.900 | **0** | 1.15 | 13.2% | 164 |
| Hawkes | 0.982 | 0.316 | 0.349 | 0.050 | 0.998 | 65,818 | 1.02 | 22.8% | — |

The "invalid" column counts events and message ends a real book can't produce:
- snapped, unmatched and colliding operations
- ADDs through the opposite best
- one-sided books
- crossed message ends

The two earlier rows (≥) come from a run made before crossing ADDs were counted, so their
counts are lower bounds. That run also used the feed order of events inside a message, not
the canonical one.

## What this shows

- **Validity is solved.** The full mask gives 0 invalid events and states over 4 × 6 minutes.
  The repair counters for uncrossed levels and one-sided books are 0 as well. The mask never
  rejects a real event: 0 of 123,610 under either layout (`scripts/oracle.py`).
- **The shape is not.** Spread KS is still 0.98 and vol KS 0.90, against a noise floor of 0.014
  and 0.23. The book still drains: 13% of masked DELs hit the touch, against 1.2% for real
  ones. This is a property of the model, not of the decoder, and is what the masked training
  loss is meant to fix.
- **Event rate got worse.** Masked streams emit 23–28k events in 6 minutes, against 81k
  unmasked and 124k real. Inter-arrival KS goes from 0.037 to about 0.15. I haven't
  diagnosed this yet. A likely cause is the dt rule: about 5% of masked events have dt
  forced to > 0, and each one starts a new message.
- **Cost.** Generation is 40% slower with the full mask (164 against 273 steps/s), because the
  mask is computed in Python per stream for every ADD. That's acceptable for evaluation, and
  a known target if generation speed matters again.
- `dec_clipped` (a DEC at least as large as its level) is a size repair, not a book-state one.
  It stays at about 850 per stream, and the real-token ceiling shows the same 868, so it comes
  from the size bins, not the model.
