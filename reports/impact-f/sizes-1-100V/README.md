# Market impact (/Users/amrithpusala/counterflow/runs/phase2/f_opp, mask full)

16 pairs per size and side, order 1.0 s after the start, V = 0.046690 (median best-level size). 3919 s on cpu.

Impact is the signed mid difference between the paired streams with and without the order (positive = in the order's direction), mean ± standard error. The jump is the mid change made by the order's own updates, before the model reacts.

| Q/V | fill ratio | levels touched | jump (ticks) | I @ 0.5 s (bp) | I @ 2 s (bp) | I @ 10 s (bp) |
|---|---|---|---|---|---|---|
| 1 | 1.00 | 3.5 | 54.9 | 0.093 ± 0.098 | 0.201 ± 0.291 | -1.680 ± 0.843 |
| 4 | 1.00 | 5.6 | 99.3 | 0.087 ± 0.082 | -0.321 ± 0.301 | 0.413 ± 0.768 |
| 16 | 1.00 | 10.0 | 182.5 | 0.361 ± 0.142 | 0.017 ± 0.385 | -1.059 ± 0.974 |
| 32 | 1.00 | 14.2 | 247.1 | 0.297 ± 0.126 | 0.533 ± 0.363 | 0.772 ± 0.935 |
| 64 | 1.00 | 19.3 | 328.8 | 0.455 ± 0.132 | 0.506 ± 0.293 | 1.481 ± 0.817 |
| 100 | 1.00 | 26.9 | 430.1 | 0.230 ± 0.101 | 0.127 ± 0.282 | 1.004 ± 0.822 |

| Q/V | I @ 0.5 s (ticks) | I @ 2 s (ticks) | I @ 10 s (ticks) |
|---|---|---|---|
| 1 | 43.7 ± 46.2 | 94.6 ± 137.2 | -791.6 ± 397.2 |
| 4 | 41.0 ± 38.6 | -151.1 ± 141.6 | 194.7 ± 361.9 |
| 16 | 169.8 ± 67.1 | 7.9 ± 181.3 | -498.7 ± 458.6 |
| 32 | 139.7 ± 59.2 | 251.2 ± 171.1 | 363.8 ± 440.6 |
| 64 | 214.2 ± 62.4 | 238.1 ± 137.9 | 697.5 ± 385.0 |
| 100 | 108.5 ± 47.8 | 59.7 ± 133.0 | 472.9 ± 387.1 |

| horizon | sigma (bp) | delta [95% CI] | Y [95% CI] | Y at delta = 0.5 |
|---|---|---|---|---|
| 0.5 s | 0.452 | 0.26 [0.00, 0.56] | 0.23 [0.06, 0.51] | 0.08 [0.05, 0.13] |
| 2 s | 1.253 | 0.48 [0.00, 3.00] | 0.03 [-0.00, 0.30] | 0.03 [-0.00, 0.06] |
| 10 s | 3.363 | 1.02 [0.03, 3.00] | 0.00 [0.00, 0.08] | 0.03 [0.00, 0.07] |
