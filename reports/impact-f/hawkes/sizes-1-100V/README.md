# Market impact (/Users/amrithpusala/counterflow/runs/phase2/f_opp, hawkes, mask none)

16 pairs per size and side, order 1.0 s after the start, V = 0.046690 (median best-level size). 54 s on cpu.

Impact is the signed mid difference between the paired streams with and without the order (positive = in the order's direction), mean ± standard error. The jump is the mid change made by the order's own updates, before the model reacts.

| Q/V | fill ratio | levels touched | jump (ticks) | I @ 0.5 s (bp) | I @ 2 s (bp) | I @ 10 s (bp) |
|---|---|---|---|---|---|---|
| 1 | 1.00 | 2.9 | 95.6 | 0.088 ± 0.033 | -0.052 ± 0.107 | 0.113 ± 0.111 |
| 4 | 1.00 | 2.7 | 92.9 | 0.082 ± 0.047 | 0.044 ± 0.089 | 0.198 ± 0.340 |
| 16 | 1.00 | 5.6 | 151.5 | 0.221 ± 0.051 | 0.144 ± 0.042 | 0.025 ± 0.136 |
| 32 | 1.00 | 8.2 | 186.0 | 0.167 ± 0.077 | 0.251 ± 0.091 | 0.182 ± 0.216 |
| 64 | 1.00 | 13.6 | 280.0 | 0.318 ± 0.139 | 0.237 ± 0.133 | 0.421 ± 0.259 |
| 100 | 1.00 | 18.5 | 384.0 | 0.681 ± 0.152 | 0.616 ± 0.148 | 0.755 ± 0.193 |

| Q/V | I @ 0.5 s (ticks) | I @ 2 s (ticks) | I @ 10 s (ticks) |
|---|---|---|---|
| 1 | 41.3 ± 15.5 | -24.7 ± 50.4 | 53.2 ± 52.2 |
| 4 | 38.7 ± 22.2 | 20.7 ± 41.7 | 93.1 ± 160.0 |
| 16 | 104.0 ± 23.9 | 67.8 ± 19.7 | 11.8 ± 63.8 |
| 32 | 78.8 ± 36.1 | 118.1 ± 42.8 | 85.7 ± 101.8 |
| 64 | 149.7 ± 65.4 | 111.6 ± 62.5 | 198.2 ± 122.2 |
| 100 | 320.8 ± 71.4 | 290.0 ± 69.7 | 355.4 ± 90.7 |

| horizon | sigma (bp) | delta [95% CI] | Y [95% CI] | Y at delta = 0.5 |
|---|---|---|---|---|
| 0.5 s | 1.147 | 0.46 [0.23, 0.98] | 0.05 [0.01, 0.09] | 0.04 [0.03, 0.05] |
| 2 s | 1.808 | 0.75 [0.33, 1.21] | 0.01 [0.00, 0.04] | 0.02 [0.01, 0.03] |
| 10 s | 4.474 | 1.37 [0.00, 3.00] | 0.00 [0.00, 0.05] | 0.01 [0.01, 0.02] |
