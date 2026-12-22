### KS statistic (0 = identical, 1 = disjoint)

| source | spread | returns | inter_arrival | order_size | vol_clustering |
|---|---|---|---|---|---|
| noise floor (real 18-24 min) | 0.014 | 0.050 | 0.017 | 0.045 | 0.227 |
| tokenizer ceiling (real tokens) | 0.002 | 0.019 | 0.005 | 0.034 | 0.094 |
| hawkes | 0.982 ± 0.001 | 0.316 ± 0.017 | 0.349 ± 0.005 | 0.050 ± 0.001 | 0.998 ± 0.003 |
| model | 0.988 ± 0.003 | 0.410 ± 0.130 | 0.037 ± 0.006 | 0.069 ± 0.002 | 0.923 ± 0.133 |

### Wasserstein-1 / std of real sample

| source | spread | returns | inter_arrival | order_size | vol_clustering |
|---|---|---|---|---|---|
| noise floor (real 18-24 min) | 0.081 | 0.089 | 0.026 | 0.018 | 0.369 |
| tokenizer ceiling (real tokens) | 0.013 | 0.026 | 0.009 | 0.022 | 0.081 |
| hawkes | 225.816 ± 41.362 | 14.487 ± 4.763 | 0.910 ± 0.008 | 0.030 ± 0.002 | 89.064 ± 30.944 |
| model | 9461.950 ± 5156.461 | 583.232 ± 148.021 | 0.053 ± 0.010 | 0.044 ± 0.000 | 3248.297 ± 574.754 |

### Wasserstein-1 in metric units

| source | spread (ticks) | returns (bp) | inter_arrival (s) | order_size (BTC) | vol_clustering (bp) |
|---|---|---|---|---|---|
| noise floor (real 18-24 min) | 1.0581 | 0.0636 | 0.0006 | 0.0171 | 0.0774 |
| tokenizer ceiling (real tokens) | 0.1642 | 0.0185 | 0.0002 | 0.0212 | 0.0170 |
| hawkes | 2934.2249 ± 537.4546 | 10.3044 ± 3.3877 | 0.0205 ± 0.0002 | 0.0287 ± 0.0018 | 18.7000 ± 6.4969 |
| model | 122947.4993 ± 67002.4710 | 414.8485 ± 105.2861 | 0.0012 ± 0.0002 | 0.0424 ± 0.0004 | 682.0120 ± 120.6752 |

### Volatility clustering: mean |ACF(|r|) gap| over lags 1-30 s

| source | acf gap |
|---|---|
| noise floor (real 18-24 min) | 0.064 |
| tokenizer ceiling (real tokens) | 0.021 |
| hawkes | 0.075 ± 0.017 |
| model | 0.118 ± 0.041 |

Real ACF(|r|) at lags 1, 5, 10: 0.065, 0.068, -0.028

### Medians and p99 (real vs each source, pooled over streams)

| source | spread med / p99 | returns med / p99 | inter_arrival med / p99 | order_size med / p99 | vol_clustering med / p99 |
|---|---|---|---|---|---|
| real held-out | 1 / 38.03 | 0 / 1.998 | 0.05023 / 0.1326 | 0.08687 / 1.533 | 0.6298 / 1.222 |
| noise floor (real 18-24 min) | 1 / 49 | 0 / 2.331 | 0.05034 / 0.1288 | 0.1018 / 1.529 | 0.6209 / 1.084 |
| tokenizer ceiling (real tokens) | 1 / 32.02 | 0 / 2.213 | 0.05021 / 0.1295 | 0.08197 / 1.53 | 0.6451 / 1.178 |
| hawkes | 856.1 / 3.395e+04 | 0.02605 / 76.12 | 0.03704 / 0.1794 | 0.09648 / 1.53 | 15.68 / 47.57 |
| model | 7.808e+04 / 9.05e+05 | 1.506 / 2466 | 0.05053 / 0.1339 | 0.1694 / 1.526 | 521.8 / 2673 |

### Decoder repairs (SimStats, mean per stream)

| source | events | snapped | add_collisions | dec_clipped | uncrossed | unmatched | one_sided |
|---|---|---|---|---|---|---|---|
| tokenizer ceiling (real tokens) | 123,610 | 1,226 | 22 | 867 | 0 | 0 | 0 |
| hawkes | 116,758 | 64,371 | 277 | 3,389 | 635 | 0 | 0 |
| model | 81,247 | 46,249 | 166 | 2,204 | 8,040 | 2 | 17,592 |

Generation: 4 streams, 601,200 sampling steps in 2335 s (257 steps/s, each step one token for every stream), checkpoint step 1200, temperature 1.0.

Training: 3,378,176 params, 1200 steps in 1350 s (29,012 tokens/s on MPS), best val loss 1.6226 nats/token. Hawkes: mu=18.663/s, alpha=5.95e-16/s, beta=0.751/s, branching=7.92e-16.
