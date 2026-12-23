### KS statistic (0 = identical, 1 = disjoint)

| source | spread | returns | inter_arrival | order_size | vol_clustering | invalid states | DEL per ADD | DELs at touch |
|---|---|---|---|---|---|---|---|---|
| noise floor (real 18-24 min) | 0.014 | 0.050 | 0.017 | 0.045 | 0.227 | — | — | — |
| tokenizer ceiling (real tokens) | 0.002 | 0.019 | 0.006 | 0.033 | 0.082 | 0 | — | — |
| hawkes | 0.982 ± 0.001 | 0.316 ± 0.017 | 0.349 ± 0.005 | 0.050 ± 0.001 | 0.998 ± 0.003 | 65,818 | 1.02 ± 0.00 | 22.8 ± 1.7% |
| model + full mask | 0.982 ± 0.002 | 0.318 ± 0.018 | 0.147 ± 0.005 | 0.077 ± 0.004 | 0.900 ± 0.027 | 0 | 1.15 ± 0.01 | 13.2 ± 1.1% |
| model | 0.988 ± 0.003 | 0.407 ± 0.128 | 0.037 ± 0.006 | 0.071 ± 0.002 | 0.923 ± 0.133 | ≥ 63,860 | 1.44 ± 0.38 | 38.6 ± 9.2% |
| model + level mask | 0.987 ± 0.003 | 0.408 ± 0.038 | 0.150 ± 0.010 | 0.112 ± 0.023 | 0.986 ± 0.024 | ≥ 84 | 1.52 ± 0.23 | 17.7 ± 1.7% |
| real held-out | — | — | — | — | — | 0 | 1.00 | 1.2% |

### Wasserstein-1 / std of real sample

| source | spread | returns | inter_arrival | order_size | vol_clustering |
|---|---|---|---|---|---|
| noise floor (real 18-24 min) | 0.081 | 0.089 | 0.026 | 0.018 | 0.369 |
| tokenizer ceiling (real tokens) | 0.015 | 0.033 | 0.010 | 0.020 | 0.081 |
| hawkes | 225.816 ± 41.362 | 14.487 ± 4.763 | 0.910 ± 0.008 | 0.030 ± 0.002 | 89.064 ± 30.944 |
| model + full mask | 182.105 ± 18.861 | 2.243 ± 0.291 | 0.317 ± 0.020 | 0.068 ± 0.007 | 9.940 ± 1.299 |
| model | 9274.971 ± 5435.505 | 525.681 ± 209.575 | 0.054 ± 0.011 | 0.045 ± 0.002 | 2939.538 ± 1026.359 |
| model + level mask | 466.261 ± 207.452 | 13.870 ± 8.522 | 0.340 ± 0.025 | 0.086 ± 0.012 | 82.074 ± 53.575 |

### Wasserstein-1 in metric units

| source | spread (ticks) | returns (bp) | inter_arrival (s) | order_size (BTC) | vol_clustering (bp) |
|---|---|---|---|---|---|
| noise floor (real 18-24 min) | 1.0581 | 0.0636 | 0.0006 | 0.0171 | 0.0774 |
| tokenizer ceiling (real tokens) | 0.2000 | 0.0232 | 0.0002 | 0.0191 | 0.0170 |
| hawkes | 2934.2249 ± 537.4546 | 10.3044 ± 3.3877 | 0.0205 ± 0.0002 | 0.0287 ± 0.0018 | 18.7000 ± 6.4969 |
| model + full mask | 2366.2469 ± 245.0749 | 1.5956 ± 0.2069 | 0.0071 ± 0.0005 | 0.0652 ± 0.0063 | 2.0871 ± 0.2728 |
| model | 120517.9115 ± 70628.3273 | 373.9130 ± 149.0692 | 0.0012 ± 0.0002 | 0.0429 ± 0.0017 | 617.1850 ± 215.4942 |
| model + level mask | 6058.5370 ± 2695.6093 | 9.8655 ± 6.0620 | 0.0077 ± 0.0006 | 0.0824 ± 0.0112 | 17.2323 ± 11.2486 |

### Volatility clustering: mean |ACF(|r|) gap| over lags 1-30 s

| source | acf gap |
|---|---|
| noise floor (real 18-24 min) | 0.064 |
| tokenizer ceiling (real tokens) | 0.026 |
| hawkes | 0.075 ± 0.017 |
| model + full mask | 0.060 ± 0.010 |
| model | 0.108 ± 0.019 |
| model + level mask | 0.053 ± 0.005 |

Real ACF(|r|) at lags 1, 5, 10: 0.065, 0.068, -0.028

### Medians and p99 (real vs each source, pooled over streams)

| source | spread med / p99 | returns med / p99 | inter_arrival med / p99 | order_size med / p99 | vol_clustering med / p99 |
|---|---|---|---|---|---|
| real held-out | 1 / 38.03 | 0 / 1.998 | 0.05023 / 0.1326 | 0.08687 / 1.533 | 0.6298 / 1.222 |
| noise floor (real 18-24 min) | 1 / 49 | 0 / 2.331 | 0.05034 / 0.1288 | 0.1018 / 1.529 | 0.6209 / 1.084 |
| tokenizer ceiling (real tokens) | 1 / 31.01 | 0 / 2.22 | 0.05022 / 0.1309 | 0.08413 / 1.531 | 0.6255 / 1.224 |
| hawkes | 856.1 / 3.395e+04 | 0.02605 / 76.12 | 0.03704 / 0.1794 | 0.09648 / 1.53 | 15.68 / 47.57 |
| model + full mask | 1964 / 8066 | 0.26 / 10.81 | 0.05349 / 0.158 | 0.02971 / 1.503 | 2.681 / 4.705 |
| model | 7.81e+04 / 8.352e+05 | 1.207 / 2384 | 0.05054 / 0.135 | 0.1824 / 1.527 | 442.7 / 2563 |
| model + level mask | 4096 / 3.138e+04 | 0.6402 / 55.25 | 0.05354 / 0.1621 | 0.02198 / 1.494 | 11.25 / 137.1 |

### Decoder repairs and invalid states (SimStats, mean per stream)

invalid = unmatched + snapped + add_collisions + crossing_adds + one_sided + crossed_groups (target 0). dec_clipped is a size repair, counted separately. Runs made before crossing_adds was counted show it as 0, so their invalid count is a lower bound.

| source | events | snapped | unmatched | add_collisions | crossing_adds | one_sided | crossed_groups | uncrossed | dec_clipped | far_resolved | far_redrawn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tokenizer ceiling (real tokens) | 123,610 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 868 | 1,250 | 80 |
| hawkes | 116,758 | 64,371 | 0 | 277 | 784 | 0 | 386 | 635 | 3,389 | 0 | 0 |
| model + full mask | 27,699 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 864 | 1,917 | 12 |
| model | 80,963 | 46,144 | 2 | 166 | 0 | 17,517 | 31 | 6,551 | 2,205 | 0 | 0 |
| model + level mask | 23,440 | 0 | 0 | 63 | 0 | 0 | 21 | 3,201 | 813 | 2,253 | 0 |

### Placement (mean per stream)

del_at_touch = share of DELs at or inside the same-side best; add_inside_spread = share of ADDs inside the spread; del_per_add = DEL count / ADD count.

| source | del_at_touch | add_inside_spread | del_per_add |
|---|---|---|---|
| hawkes | 0.228 | 0.259 | 1.020 |
| model + full mask | 0.132 | 0.161 | 1.153 |
| real held-out | 0.012 | 0.039 | 1.001 |
| model | 0.386 | 0.581 | 1.442 |
| model + level mask | 0.177 | 0.292 | 1.519 |

Generation (model + full mask): 4 streams, 173,292 sampling steps in 1055 s (164 steps/s; one step = one token per stream), checkpoint step 1200, temperature 1.0.
Generation (model): 4 streams, 601,200 sampling steps in 2201 s (273 steps/s; one step = one token per stream), checkpoint step 1200, temperature 1.0.
Generation (model + level mask): 4 streams, 157,068 sampling steps in 712 s (221 steps/s; one step = one token per stream), checkpoint step 1200, temperature 1.0.

Book mask (model + full mask), mean per stream: constrained_events=27,699, dt_forced_same=2,045, dt_forced_new=1,347, kind_forbidden=0, fallback=0.

Book mask (model + level mask), mean per stream: constrained_events=13,905, dt_forced_same=2,750, dt_forced_new=1,447, fallback=0.
