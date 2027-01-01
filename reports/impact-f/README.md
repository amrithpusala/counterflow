# Model F: market impact (2026-12-30, Hawkes comparison 2027-01-01)

**Result:** model F's impact barely grows with order size. A market order's own updates move the mid in proportion to how many levels it clears, and about half of that move remains 0.5 s later. The Hawkes baseline, which never reacts to the book, keeps a similar share, so most of that give-back is mechanical, not a learned reaction: the two agree within noise at every size except the largest, 100 V, where the model keeps clearly less (108 vs 321 ticks, 2.5 standard errors apart). Beyond 0.5 s the model's paired difference is noise at 16 pairs. The square-root law can't be confirmed or rejected: at 0.5 s the fitted exponent is 0.26 [0.00, 0.56] on large orders, and the interval is far wider at 2 and 10 s.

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
- **No real-data reference.** The recording has no trades, only book updates, so there is no measured real impact to compare against. The Hawkes baseline below is the no-reaction reference.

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

## Against the Hawkes baseline (`hawkes/`)

The run's Hawkes baseline (message arrivals fitted on the train window, i.i.d. train marks) through the same sweep: same start book, sizes, pairs and seeds. Its arrivals and marks ignore the book, so whatever impact it shows is mechanical: the order's own updates, plus later marks placed relative to the moved best prices (with `touch_opp`, "1 tick from the opposite best" lands inside the widened spread and refills it). It is decoded with mask "none", as in `evaluate.py`.

Large orders, impact at 0.5 s in ticks (kept = impact / jump):

| Q/V | model: levels | model: jump | model: I @ 0.5 s | kept | Hawkes: levels | Hawkes: jump | Hawkes: I @ 0.5 s | kept | model - Hawkes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3.5 | 55 | 44 ± 46 | 0.80 | 2.9 | 96 | 41 ± 16 | 0.43 | 2 ± 49 |
| 4 | 5.6 | 99 | 41 ± 39 | 0.41 | 2.7 | 93 | 39 ± 22 | 0.42 | 2 ± 44 |
| 16 | 10.0 | 183 | 170 ± 67 | 0.93 | 5.6 | 152 | 104 ± 24 | 0.69 | 66 ± 71 |
| 32 | 14.2 | 247 | 140 ± 59 | 0.57 | 8.2 | 186 | 79 ± 36 | 0.42 | 61 ± 69 |
| 64 | 19.3 | 329 | 214 ± 62 | 0.65 | 13.6 | 280 | 150 ± 65 | 0.53 | 65 ± 90 |
| 100 | 26.9 | 430 | 108 ± 48 | 0.25 | 18.5 | 384 | 321 ± 71 | 0.84 | -212 ± 86 |

- **The give-back is mostly mechanical.** Summed over sizes, Hawkes keeps 62% of its jump at 0.5 s and the model 53%. Only at 100 V is the gap clear of the noise.
- **Each arm meets its own book.** The order lands 1 s after the start, into a book each simulator has evolved itself, so levels touched and jumps differ: Hawkes' book is deeper at the touch (fewer levels per size). The two Hawkes sweeps also use different streams per size (the seed depends on the size's index), so the same size can touch different depths across sweeps (1 V: 2.1 vs 2.9 levels).
- **Hawkes is less noisy at 10 s**, where its impact at 100 V is still 355 ± 91 ticks, and its fits give delta = 0.46 [0.23, 0.98] at 0.5 s (large orders). Its no-order mid is noisier, though (sigma 1.15 bp at 0.5 s vs 0.45 for the model), so its Y is as small as the model's (0.04 at delta = 0.5).

Full tables, fits and plots: `hawkes/sizes-0.1-16V` and `hawkes/sizes-1-100V`. Each took about a minute on CPU.

## Reproduce

    uv run python scripts/impact.py --data ~/counterflow-data/live --run runs/phase2/f_opp \
        --report reports/impact-f/sizes-0.1-16V --parts '{"train":[0,360]}' \
        --pairs 16 --horizons 0.5 2 10
    uv run python scripts/impact.py --data ~/counterflow-data/live --run runs/phase2/f_opp \
        --report reports/impact-f/sizes-1-100V --parts '{"train":[0,360]}' \
        --pairs 16 --horizons 0.5 2 10 --multiples 1 4 16 32 64 100

    uv run python scripts/impact.py --simulator hawkes --data ~/counterflow-data/live \
        --run runs/phase2/f_opp --report reports/impact-f/hawkes/sizes-0.1-16V \
        --parts '{"train":[0,360]}' --pairs 16 --horizons 0.5 2 10 \
        --multiples 0.1 0.25 0.5 1 2 4 8 16
    uv run python scripts/impact.py --simulator hawkes --data ~/counterflow-data/live \
        --run runs/phase2/f_opp --report reports/impact-f/hawkes/sizes-1-100V \
        --parts '{"train":[0,360]}' --pairs 16 --horizons 0.5 2 10 --multiples 1 4 16 32 64 100

The two model runs took 5,253 s and 3,919 s on CPU. The first ran at commit 78dbfd9, before the tick columns, so rerunning it today adds them; its other numbers are reproducible with the same seed.

These results carry no KS or W1 rows, so they are not part of `reports/fidelity_baseline.json`.
