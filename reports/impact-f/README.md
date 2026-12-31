# Model F: market impact (2026-12-30)

**Result:** model F's impact barely grows with order size. A market order's own updates move the mid in proportion to how many levels it clears, and the model gives about half of that move back within 0.5 s. Beyond 0.5 s the paired difference is noise at 16 pairs. The square-root law can't be confirmed or rejected: at 0.5 s the fitted exponent is 0.26 [0.00, 0.56] on large orders, and the interval is far wider at 2 and 10 s.

Model F: `reports/phase2-f`. Start book and prompt: the end of F's train window, minute 360 of the Coinbase BTC-USD live recording (mid 47,093.765, 1-cent tick, so **1 bp = 471 ticks**). V = 0.046690 BTC, the median size of updates at the best bid or ask in the train window. Each size is sent as a buy and as a sell 1 s after the start, 16 paired streams each (32 pairs per size), full book mask, temperature 1, CPU.

Two sweeps, each with its own folder holding the script's `README.md`, `results.json` and `impact.png`:
- `sizes-0.1-16V`: 0.1 to 16 V (0.0047 to 0.75 BTC). It ran before the tick columns existed, so it reports bp only. Its files are kept as the run wrote them.
- `sizes-1-100V`: 1 to 100 V (0.047 to 4.7 BTC), large enough to clear many levels. It reports ticks, the levels touched and the order's own jump.

## Large orders (`sizes-1-100V`)

The jump is the mid change made by the order's own updates, before the model reacts. Impact is the signed mid difference between paired streams with and without the order, mean ± standard error over 32 pairs.

| Q/V | BTC | levels touched | jump (ticks) | jump (bp) | I @ 0.5 s (ticks) | I @ 2 s (ticks) | I @ 10 s (ticks) |
|---|---|---|---|---|---|---|---|
| 1 | 0.047 | 3.5 | 54.9 | 0.12 | 43.7 ± 46.2 | 94.6 ± 137.2 | -791.6 ± 397.2 |
| 4 | 0.19 | 5.6 | 99.3 | 0.21 | 41.0 ± 38.6 | -151.1 ± 141.6 | 194.7 ± 361.9 |
| 16 | 0.75 | 10.0 | 182.5 | 0.39 | 169.8 ± 67.1 | 7.9 ± 181.3 | -498.7 ± 458.6 |
| 32 | 1.49 | 14.2 | 247.1 | 0.52 | 139.7 ± 59.2 | 251.2 ± 171.1 | 363.8 ± 440.6 |
| 64 | 2.99 | 19.3 | 328.8 | 0.70 | 214.2 ± 62.4 | 238.1 ± 137.9 | 697.5 ± 385.0 |
| 100 | 4.67 | 26.9 | 430.1 | 0.91 | 108.5 ± 47.8 | 59.7 ± 133.0 | 472.9 ± 387.1 |

- **The order's own move.** The jump is fixed by the start book, not by the model, so it measures the book's depth: 3.5 levels and 55 ticks at 1 V, rising to 27 levels and 430 ticks at 100 V. Even 4.7 BTC moves the mid by under 1 bp, which is why the bp-only small sweep looks flat.
- **What the model does next.** At 0.5 s the impact is below the jump at every size from 4 V up. Summed over sizes, 718 of 1,343 jump ticks (53%) remain. The fraction per size ranges from 25% (100 V) to 93% (16 V), with standard errors of 40-70 ticks.
- **Later horizons.** At 2 and 10 s the standard errors (130-460 ticks) exceed most means. The no-order streams spread apart fast: sigma is 1.25 bp (590 ticks) at 2 s and 3.36 bp (1,580 ticks) at 10 s, which is wider than any jump. Measuring there needs far more pairs.
- **No real-data reference yet.** The recording has no trades, only book updates, so there is no measured real impact to compare against. A Hawkes run through the same harness (ROADMAP item 5) is the planned comparison.

## Small orders (`sizes-0.1-16V`, as recorded)

| Q/V | I @ 0.5 s (bp) | I @ 2 s (bp) | I @ 10 s (bp) |
|---|---|---|---|
| 0.1 | 0.075 ± 0.072 | 0.239 ± 0.264 | -0.106 ± 0.812 |
| 0.25 | 0.111 ± 0.102 | -0.060 ± 0.397 | 0.097 ± 0.834 |
| 0.5 | 0.131 ± 0.129 | -0.118 ± 0.352 | -0.592 ± 0.957 |
| 1 | 0.056 ± 0.094 | 0.122 ± 0.317 | 0.317 ± 0.684 |
| 2 | 0.247 ± 0.072 | 0.192 ± 0.245 | 0.797 ± 0.885 |
| 4 | 0.057 ± 0.095 | -0.058 ± 0.240 | 0.380 ± 0.720 |
| 8 | -0.166 ± 0.113 | -0.022 ± 0.263 | 0.558 ± 0.807 |
| 16 | 0.175 ± 0.092 | 0.101 ± 0.264 | -0.242 ± 0.998 |

Every order in both sweeps filled completely.

## Square-root law fits, I = Y sigma (Q/V)^delta

| horizon | sigma (bp) | small: delta [95% CI] | large: delta [95% CI] | small: Y at delta = 0.5 | large: Y at delta = 0.5 |
|---|---|---|---|---|---|
| 0.5 s | 0.46 | 0.01 [0.00, 0.43] | 0.26 [0.00, 0.56] | 0.09 [0.02, 0.17] | 0.08 [0.05, 0.13] |
| 2 s | 1.23-1.25 | 0.00 [0.00, 3.00] | 0.48 [0.00, 3.00] | 0.02 [-0.06, 0.09] | 0.03 [-0.00, 0.06] |
| 10 s | 3.30-3.36 | 0.24 [0.00, 3.00] | 1.02 [0.03, 3.00] | 0.03 [-0.07, 0.14] | 0.03 [0.00, 0.07] |

delta is bounded to [0, 3] in the fit, so an interval reaching 3.00 means the data don't constrain it. Studies of real markets typically find delta near 0.5 and Y of order 1. Model F's Y at delta = 0.5 is 0.03-0.09, an order of magnitude smaller.

## Reproduce

    uv run python scripts/impact.py --data ~/counterflow-data/live --run runs/phase2/f_opp \
        --report reports/impact-f/sizes-0.1-16V --parts '{"train":[0,360]}' \
        --pairs 16 --horizons 0.5 2 10
    uv run python scripts/impact.py --data ~/counterflow-data/live --run runs/phase2/f_opp \
        --report reports/impact-f/sizes-1-100V --parts '{"train":[0,360]}' \
        --pairs 16 --horizons 0.5 2 10 --multiples 1 4 16 32 64 100

The two runs took 5,253 s and 3,919 s on CPU. The first ran at commit 78dbfd9, before the tick columns, so rerunning it today adds them; its other numbers are reproducible with the same seed.

These results carry no KS or W1 rows, so they are not part of `reports/fidelity_baseline.json`.
