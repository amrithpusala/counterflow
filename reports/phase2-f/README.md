# Model F: 3-window eval (2026-12-28)

**Result:** the spread KS falls from 0.99 to 0.47, the first large spread gain since Phase 1. 1 s returns and volatility clustering got worse than the Phase 2 model's, and F's price drifts upward in every stream.

Model F: 9.4M params, `touch_opp` layout, spread and activity inputs, masked loss, warm-started from E (`reports/spread`). Same protocol as `reports/phase2`:
- Coinbase BTC-USD, held-out windows at minutes 390, 420 and 450.
- First 6 minutes of each window, 2 streams per window, full book mask, temperature 1.
- Results pooled over the 3 windows.

Reproduce, for T in 390 420 450:

    uv run python scripts/evaluate.py --data ~/counterflow-data/live --run runs/phase2/f_opp \
        --report reports/phase2-f/windows/wT \
        --parts '{"train":[0,T],"floor":[T-6,T],"test":[T,T+6]}' --horizon 360 --streams 2 \
        --model-name "model F (9.4M, touch_opp, spread+activity)" --model-modes full
    uv run python scripts/report.py --concat --results reports/phase2-f/windows/w*/results.json

## Against the Phase 2 model (mean ± std over windows; full tables in `tables.md`)

| KS (0 = identical) | spread | 1 s returns | inter-arrival | order size | vol clustering | invalid | DELs at touch |
|---|---|---|---|---|---|---|---|
| real vs real (noise floor) | 0.011 | 0.078 | 0.016 | 0.044 | 0.293 | — | 1.0% (real) |
| Phase 2 model (C, `touch_dt`) | 0.990 ± 0.005 | **0.266** ± 0.038 | **0.063** ± 0.011 | **0.081** ± 0.022 | **0.703** ± 0.137 | 0 | **1.6%** |
| model F | **0.465** ± 0.020 | 0.383 ± 0.030 | 0.082 ± 0.012 | 0.097 ± 0.010 | 0.876 ± 0.094 | 0 | 2.4% |

| W1 in metric units | spread (ticks) | 1 s returns (bp) | inter-arrival (s) | order size (BTC) | vol clustering (bp) |
|---|---|---|---|---|---|
| noise floor | 0.64 | 0.092 | 0.0060 | 0.029 | 0.150 |
| Phase 2 model (C) | 5,321 | **0.46** | **0.0039** | **0.039** | **0.46** |
| model F | **36.6** | 0.77 | 0.0052 | 0.060 | 0.80 |

| median / p99 | spread (ticks) | 1 s returns (bp) |
|---|---|---|
| real | 1 / 21 | 0 / 2.2 |
| Phase 2 model (C) | 3,934 / 14,110 | −0.0004 / 2.9 |
| model F | 1 / 417 | 0.18 / 4.6 |

- **Spread:** F's median spread is 1 tick, as in real data. The p99 is still 20× real: the spread holds 1 tick only part of the time (52–68% in the 60 s diagnostic).
- **Returns and volatility:** F's mid moves too much and too steadily. Return std is 1.3–1.5 bp against real 0.5–0.7. The median 1 s return is positive in all 6 streams (0.10–0.30 bp, real 0), so the price drifts up. C's wide, frozen book barely moved the mid, so its better returns scores largely reflect that. A likely cause of F's excess is the touch churning at 6–8× the real rate (`reports/spread`); this isn't tested.
- **Invalid states:** 0 in every stream: no snapped, unmatched, colliding or crossing events. The decoder still made size and price repairs, as means per stream: 5,779 clipped DECs, 1,712 far prices resolved and 17 far prices redrawn, out of 224,833 events.
- **Speed:** 410 steps/s; a 6-minute window with 2 streams takes 45–50 min.
- **Hawkes rows** differ from `reports/phase2` because Hawkes is refit and decoded with F's tokenizer. The floor and ceiling rows are identical.
