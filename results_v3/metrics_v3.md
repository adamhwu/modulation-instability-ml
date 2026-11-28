# v3 metrics

| model | val spectrum | val map | test spectrum | test map | median ‖g‖ | steps with ‖g‖ > 1e3 | chaos score |
|---|---|---|---|---|---|---|---|
| v2 ABC, 2048 shots (3 seeds) | 0.0696 | 0.1013 | 0.0682 | 0.0968 | 4.85 | 4.5% | 3.1 |
| v2 ABC, infinite shots (extrapolated e0) | 0.0696 | 0.1007 | 0.0682 | 0.0961 |  |  |  |
| LNA, end to end (1 seed) | 0.1256 | 0.1172 | 0.1348 | 0.1133 | 0.503 | 0.1% | 5.2 |
|   same parameters, run with 2048 MC shots | 0.1512 | 0.1182 | 0.1559 | 0.1140 |  |  |  |
| Sigma-point cone (65 paths) (1 seed) | 0.0706 | 0.1051 | 0.0702 | 0.1006 | 4.95 | 0.0% | 2.8 |
|   same parameters, run with 2048 MC shots | 0.0691 | 0.1006 | 0.0690 | 0.0956 |  |  |  |
| Sigma cone + technical-noise columns (1 seed) | 0.0708 | 0.1051 | 0.0709 | 0.1003 | 4.96 | 0.0% | 2.9 |
|   same parameters, run with 2048 MC shots | 0.0701 | 0.1013 | 0.0698 | 0.0963 |  |  |  |
| ABC, 65 random shots (matched control) (1 seed) | 0.0693 | 0.1021 | 0.0691 | 0.0976 | 4.57 | 0.0% | 3.0 |
|   same parameters, run with 65 MC shots | 0.0696 | 0.1179 | 0.0696 | 0.1145 |  |  |  |
| **2,989 training cases** |  |  |  |  |  |  |  |
| Sigma-point cone, 2,989 cases (1 seed) | 0.0591 | 0.1022 | 0.0588 | 0.0974 | 3.58 | 0.0% | 2.5 |
|   same parameters, run with 2048 MC shots | 0.0630 | 0.1005 | 0.0617 | 0.0957 |  |  |  |
| v2 ABC, Monte Carlo training, 2,989 cases (1 seed, 1024 shots) | 0.0584 | 0.0987 | 0.0587 | 0.0939 | 5.11 | 0.4% | 3.1 |
| MLP, 2,989 cases (v2, 3 seeds) | 0.0601 | 0.0863 | 0.0639 | 0.0816 |  |  |  |
| **300 training cases (reference)** |  |  |  |  |  |  |  |
| MLP, 300 cases (v2, 3 seeds) | 0.0799 | 0.0965 | 0.0767 | 0.0923 |  |  |  |

Stage 0 (val, mean of 3 ABC seeds): map RMSE by shots {"256": 0.1051, "1024": 0.1018, "2048": 0.1013, "4096": 0.1009}; e0 = 0.1007 ± 0.0003; with the 0.016 data noise floor removed: 0.0994.

Chaos score = log growth of a small in-band perturbation through the trained network (physical fibre model: 4.9).  RMSE on [0,1] scales.  New v3 models are 1 seed each.
