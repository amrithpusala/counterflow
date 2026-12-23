### KS statistic (0 = identical, 1 = disjoint)

| source | spread | returns | inter_arrival | order_size | vol_clustering | invalid states | DEL per ADD | DELs at touch |
|---|---|---|---|---|---|---|---|---|
| noise floor (previous real window) | 0.011 ± 0.006 | 0.078 ± 0.011 | 0.016 ± 0.003 | 0.044 ± 0.012 | 0.293 ± 0.046 | — | — | — |
| tokenizer ceiling (real tokens) | 0.001 ± 0.000 | 0.014 ± 0.002 | 0.017 ± 0.003 | 0.052 ± 0.001 | 0.095 ± 0.018 | 2 | — | — |
| hawkes | 0.988 ± 0.002 | 0.318 ± 0.019 | 0.331 ± 0.008 | 0.092 ± 0.014 | 0.882 ± 0.083 | 89,338 | 1.01 ± 0.00 | 3.4 ± 0.0% |
| Phase 2 model (9.4M, touch_dt, masked loss) + full mask | 0.990 ± 0.005 | 0.266 ± 0.038 | 0.063 ± 0.011 | 0.081 ± 0.022 | 0.703 ± 0.137 | 0 | 1.00 ± 0.00 | 1.6 ± 0.1% |
| Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask | 0.980 ± 0.006 | 0.362 ± 0.043 | 0.077 ± 0.016 | 0.084 ± 0.016 | 0.984 ± 0.025 | 0 | 1.11 ± 0.04 | 10.1 ± 1.1% |
| real held-out | — | — | — | — | — | 0 | 1.00 ± 0.00 | 1.0 ± 0.0% |

### Wasserstein-1 / std of real sample

| source | spread | returns | inter_arrival | order_size | vol_clustering |
|---|---|---|---|---|---|
| noise floor (previous real window) | 0.055 ± 0.038 | 0.156 ± 0.003 | 0.241 ± 0.136 | 0.042 ± 0.019 | 0.675 ± 0.176 |
| tokenizer ceiling (real tokens) | 0.009 ± 0.002 | 0.033 ± 0.004 | 0.017 ± 0.004 | 0.028 ± 0.015 | 0.105 ± 0.025 |
| hawkes | 3074.439 ± 1831.306 | 1.468 ± 0.311 | 0.687 ± 0.065 | 0.078 ± 0.012 | 5.578 ± 1.668 |
| Phase 2 model (9.4M, touch_dt, masked loss) + full mask | 450.209 ± 253.245 | 0.802 ± 0.148 | 0.159 ± 0.030 | 0.052 ± 0.008 | 2.127 ± 0.652 |
| Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask | 121.413 ± 65.515 | 2.121 ± 0.734 | 0.148 ± 0.045 | 0.080 ± 0.021 | 7.242 ± 3.444 |

### Wasserstein-1 in metric units

| source | spread (ticks) | returns (bp) | inter_arrival (s) | order_size (BTC) | vol_clustering (bp) |
|---|---|---|---|---|---|
| noise floor (previous real window) | 0.6406 ± 0.2213 | 0.0917 ± 0.0110 | 0.0060 ± 0.0035 | 0.0291 ± 0.0088 | 0.1502 ± 0.0341 |
| tokenizer ceiling (real tokens) | 0.1634 ± 0.1252 | 0.0199 ± 0.0042 | 0.0004 ± 0.0001 | 0.0195 ± 0.0070 | 0.0249 ± 0.0090 |
| hawkes | 36362.8927 ± 12407.7988 | 0.8410 ± 0.0890 | 0.0167 ± 0.0008 | 0.0578 ± 0.0063 | 1.2051 ± 0.0883 |
| Phase 2 model (9.4M, touch_dt, masked loss) + full mask | 5320.8268 ± 1567.5844 | 0.4616 ± 0.0346 | 0.0039 ± 0.0009 | 0.0385 ± 0.0029 | 0.4590 ± 0.0370 |
| Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask | 1434.8373 ± 260.0191 | 1.1940 ± 0.2520 | 0.0036 ± 0.0011 | 0.0586 ± 0.0120 | 1.5069 ± 0.3510 |

### Volatility clustering: mean |ACF(|r|) gap| over lags 1-30 s

| source | acf gap |
|---|---|
| noise floor (previous real window) | 0.056 ± 0.003 |
| tokenizer ceiling (real tokens) | 0.023 ± 0.005 |
| hawkes | 0.054 ± 0.009 |
| Phase 2 model (9.4M, touch_dt, masked loss) + full mask | 0.056 ± 0.010 |
| Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask | 0.064 ± 0.008 |

Real ACF(|r|) at lags 1, 5, 10: 0.154, 0.181, 0.021

### Medians and p99 (real vs each source, pooled over streams)

| source | spread med / p99 | returns med / p99 | inter_arrival med / p99 | order_size med / p99 | vol_clustering med / p99 |
|---|---|---|---|---|---|
| real held-out | 1 / 21.02 | 0 / 2.215 | 0.05032 / 0.1437 | 0.02845 / 1.495 | 0.5889 / 1.134 |
| noise floor (previous real window) | 1 / 27.01 | 0 / 1.408 | 0.05058 / 0.139 | 0.02823 / 1.5 | 0.4606 / 1.125 |
| tokenizer ceiling (real tokens) | 1 / 22.69 | 0 / 1.842 | 0.05051 / 0.1487 | 0.04138 / 1.842 | 0.4986 / 0.9601 |
| hawkes | 3.691e+04 / 9.402e+04 | -0.004286 / 4.784 | 0.03581 / 0.1749 | 0.1896 / 1.932 | 1.569 / 3.942 |
| Phase 2 model (9.4M, touch_dt, masked loss) + full mask | 3934 / 1.411e+04 | -0.0003564 / 2.893 | 0.05017 / 0.125 | 0.1047 / 1.778 | 0.9923 / 1.507 |
| Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask | 1182 / 5559 | 0.07559 / 6.497 | 0.04955 / 0.1575 | 0.02815 / 1.46 | 2.052 / 3.388 |

### Decoder repairs and invalid states (SimStats, mean per stream)

invalid = unmatched + snapped + add_collisions + crossing_adds + one_sided + crossed_groups (target 0). dec_clipped is a size repair, counted separately. Runs made before crossing_adds was counted show it as 0, so their invalid count is a lower bound.

| source | events | snapped | unmatched | add_collisions | crossing_adds | one_sided | crossed_groups | uncrossed | dec_clipped | far_resolved | far_redrawn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tokenizer ceiling (real tokens) | 93,409 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 689 | 2,118 | 74 |
| hawkes | 170,204 | 88,221 | 0 | 952 | 108 | 0 | 56 | 183 | 4,446 | 0 | 0 |
| Phase 2 model (9.4M, touch_dt, masked loss) + full mask | 163,080 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3,996 | 1,634 | 30 |
| Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask | 39,176 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1,281 | 3,501 | 12 |

### Placement (mean per stream)

del_at_touch = share of DELs at or inside the same-side best; add_inside_spread = share of ADDs inside the spread; del_per_add = DEL count / ADD count.

| source | del_at_touch | add_inside_spread | del_per_add |
|---|---|---|---|
| hawkes | 0.034 | 0.049 | 1.012 |
| Phase 2 model (9.4M, touch_dt, masked loss) + full mask | 0.016 | 0.049 | 0.998 |
| real held-out | 0.010 | 0.032 | 0.999 |
| Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask | 0.101 | 0.142 | 1.111 |

Generation (Phase 2 model (9.4M, touch_dt, masked loss) + full mask): 2 streams, 2,482,250 sampling steps in 10138 s (245 steps/s; one step = one token per stream), checkpoint step 6000, temperature 1.0.
Generation (Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask): 2 streams, 750,282 sampling steps in 2199 s (341 steps/s; one step = one token per stream), checkpoint step 2000, temperature 1.0.

Book mask (Phase 2 model (9.4M, touch_dt, masked loss) + full mask), mean per stream: constrained_events=163,080, dt_forced_same=0, dt_forced_new=0, kind_forbidden=0, fallback=0.

Book mask (Phase 1 model (3.4M, mid_block, 8 h rerun) + full mask), mean per stream: constrained_events=39,176, dt_forced_same=1,971, dt_forced_new=2,094, kind_forbidden=0, fallback=0.
