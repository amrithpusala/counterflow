### KS statistic (0 = identical, 1 = disjoint)

| source | spread | returns | inter_arrival | order_size | vol_clustering | invalid states | DEL per ADD | DELs at touch |
|---|---|---|---|---|---|---|---|---|
| noise floor (previous real window) | 0.011 ± 0.006 | 0.078 ± 0.011 | 0.016 ± 0.003 | 0.044 ± 0.012 | 0.293 ± 0.046 | — | — | — |
| tokenizer ceiling (real tokens) | 0.001 ± 0.000 | 0.014 ± 0.002 | 0.017 ± 0.003 | 0.052 ± 0.001 | 0.095 ± 0.018 | 2 | — | — |
| hawkes | 0.941 ± 0.010 | 0.399 ± 0.015 | 0.331 ± 0.008 | 0.092 ± 0.014 | 1.000 ± 0.000 | 92,004 | 1.02 ± 0.00 | 7.2 ± 0.1% |
| model F (9.4M, touch_opp, spread+activity) + full mask | 0.465 ± 0.020 | 0.383 ± 0.030 | 0.082 ± 0.012 | 0.097 ± 0.010 | 0.876 ± 0.094 | 0 | 0.99 ± 0.00 | 2.4 ± 0.1% |
| real held-out | — | — | — | — | — | 0 | 1.00 ± 0.00 | 1.0 ± 0.0% |

### Wasserstein-1 / std of real sample

| source | spread | returns | inter_arrival | order_size | vol_clustering |
|---|---|---|---|---|---|
| noise floor (previous real window) | 0.055 ± 0.038 | 0.156 ± 0.003 | 0.241 ± 0.136 | 0.042 ± 0.019 | 0.675 ± 0.176 |
| tokenizer ceiling (real tokens) | 0.009 ± 0.002 | 0.033 ± 0.004 | 0.017 ± 0.004 | 0.028 ± 0.015 | 0.105 ± 0.025 |
| hawkes | 814.715 ± 441.833 | 41.707 ± 13.791 | 0.687 ± 0.065 | 0.078 ± 0.012 | 190.080 ± 67.668 |
| model F (9.4M, touch_opp, spread+activity) + full mask | 2.970 ± 1.284 | 1.329 ± 0.240 | 0.213 ± 0.028 | 0.081 ± 0.010 | 3.689 ± 1.048 |

### Wasserstein-1 in metric units

| source | spread (ticks) | returns (bp) | inter_arrival (s) | order_size (BTC) | vol_clustering (bp) |
|---|---|---|---|---|---|
| noise floor (previous real window) | 0.6406 ± 0.2213 | 0.0917 ± 0.0110 | 0.0060 ± 0.0035 | 0.0291 ± 0.0088 | 0.1502 ± 0.0341 |
| tokenizer ceiling (real tokens) | 0.1634 ± 0.1252 | 0.0199 ± 0.0042 | 0.0004 ± 0.0001 | 0.0195 ± 0.0070 | 0.0249 ± 0.0090 |
| hawkes | 9739.2604 ± 2455.3765 | 24.1241 ± 7.2497 | 0.0167 ± 0.0008 | 0.0578 ± 0.0063 | 41.6576 ± 10.7792 |
| model F (9.4M, touch_opp, spread+activity) + full mask | 36.6193 ± 2.2960 | 0.7652 ± 0.0717 | 0.0052 ± 0.0009 | 0.0603 ± 0.0078 | 0.7980 ± 0.0578 |

### Volatility clustering: mean |ACF(|r|) gap| over lags 1-30 s

| source | acf gap |
|---|---|
| noise floor (previous real window) | 0.056 ± 0.003 |
| tokenizer ceiling (real tokens) | 0.023 ± 0.005 |
| hawkes | 0.105 ± 0.020 |
| model F (9.4M, touch_opp, spread+activity) + full mask | 0.069 ± 0.012 |

Real ACF(|r|) at lags 1, 5, 10: 0.154, 0.181, 0.021

### Medians and p99 (real vs each source, pooled over streams)

| source | spread med / p99 | returns med / p99 | inter_arrival med / p99 | order_size med / p99 | vol_clustering med / p99 |
|---|---|---|---|---|---|
| real held-out | 1 / 21.02 | 0 / 2.215 | 0.05032 / 0.1437 | 0.02845 / 1.495 | 0.5889 / 1.134 |
| noise floor (previous real window) | 1 / 27.01 | 0 / 1.408 | 0.05058 / 0.139 | 0.02823 / 1.5 | 0.4606 / 1.125 |
| tokenizer ceiling (real tokens) | 1 / 22.69 | 0 / 1.842 | 0.05051 / 0.1487 | 0.04138 / 1.842 | 0.4986 / 0.9601 |
| hawkes | 1056 / 1.222e+05 | -0.0087 / 163.5 | 0.03581 / 0.1749 | 0.1896 / 1.932 | 41.64 / 106 |
| model F (9.4M, touch_opp, spread+activity) + full mask | 1 / 416.9 | 0.1841 / 4.639 | 0.0493 / 0.1174 | 0.1554 / 1.976 | 1.36 / 1.959 |

### Decoder repairs and invalid states (SimStats, mean per stream)

invalid = unmatched + snapped + add_collisions + crossing_adds + one_sided + crossed_groups (target 0). dec_clipped is a size repair, counted separately. Runs made before crossing_adds was counted show it as 0, so their invalid count is a lower bound.

| source | events | snapped | unmatched | add_collisions | crossing_adds | one_sided | crossed_groups | uncrossed | dec_clipped | far_resolved | far_redrawn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tokenizer ceiling (real tokens) | 93,409 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 689 | 2,118 | 74 |
| hawkes | 170,204 | 89,558 | 0 | 358 | 1,388 | 0 | 700 | 1,331 | 4,363 | 0 | 0 |
| model F (9.4M, touch_opp, spread+activity) + full mask | 224,833 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5,779 | 1,712 | 17 |

### Placement (mean per stream)

del_at_touch = share of DELs at or inside the same-side best; add_inside_spread = share of ADDs inside the spread; del_per_add = DEL count / ADD count.

| source | del_at_touch | add_inside_spread | del_per_add |
|---|---|---|---|
| hawkes | 0.072 | 0.048 | 1.020 |
| model F (9.4M, touch_opp, spread+activity) + full mask | 0.024 | 0.056 | 0.991 |
| real held-out | 0.010 | 0.032 | 0.999 |

Generation (model F (9.4M, touch_opp, spread+activity) + full mask): 2 streams, 3,521,890 sampling steps in 8508 s (414 steps/s; one step = one token per stream), checkpoint step 2000, temperature 1.0.

Book mask (model F (9.4M, touch_opp, spread+activity) + full mask), mean per stream: constrained_events=224,833, dt_forced_same=0, dt_forced_new=0, kind_forbidden=0, fallback=0.
