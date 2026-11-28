# v7 metrics

RMSE in the paper's units (maps as (r + 1)/2). VRMSE of maps on |i - j| > 4. Skill = 1 - MSE / MSE(train-mean predictor).
Val = the 70 non-band val cases, 1,024 shots. Seed-structure targets: case-to-case std 0.075 (fair target), phase sensitivity 0.072 (data).

## S1.1 Phase-flip diagnostic (30 groups of training-pool cases, both seeds within 0.1 nm; BASE at 512 shots)

| fit variable | data amplitude b | BASE amplitude b | ratio | phase shift c_model - c_data (rad) | consistency of the shift over groups (0-1) | data R2 | BASE R2 |
|---|---|---|---|---|---|---|---|
| phi2 - phi1 | 0.120 | 0.029 | 0.24 | -0.84 | 0.19 | 0.096 | 0.148 |
| phi1 + phi2 | 0.059 | 0.016 | 0.27 | +0.62 | 0.28 | 0.033 | 0.039 |

Distance from the idler-pair pixel to the pixel with the strongest phase dependence (median over groups): data 17.4 px, BASE 20.3 px.

## S1.2 Input-condition scan (BASE frozen)

Influence of each factor = range of val map skill over its settings (30 val cases, 512 shots):

| factor | range of val map skill |
|---|---|
| pump wavelength offset | 0.1217 |
| seed-pump phase offset / sign | 0.0679 |
| timing delay | 0.0602 |
| common seed wavelength offset | 0.0308 |
| seed duration | 0.0121 |
| seed chirp | 0.0036 |

Confirmation on all 70 val cases at 1,024 shots (nominal + the top 5 of the screen):

| setting (differences from nominal) | spec RMSE | map RMSE | map skill | case-to-case std | phase sens. | flip amp. ratio |
|---|---|---|---|---|---|---|
| {"chirp": 0.663} | 0.0613 | 0.1027 | -0.0284 | 0.0257 | 0.0271 | 0.41 |
| {"chirp": -0.663} | 0.0612 | 0.1027 | -0.0291 | 0.0258 | 0.0270 | 0.41 |
| {"dur": 1.5} | 0.0630 | 0.1027 | -0.0296 | 0.0259 | 0.0258 | 0.39 |
| nominal | 0.0604 | 0.1028 | -0.0301 | 0.0256 | 0.0281 | 0.37 |
| {"phi_off": 0.785} | 0.0627 | 0.1031 | -0.0376 | 0.0257 | 0.0285 | 0.37 |

**Decision:** best candidate gain in val map skill +0.0016 (threshold +0.01) -> nominal input conditions kept.

## Val metrics of every model

| model | spec RMSE | map RMSE | spec VRMSE | map VRMSE | spec skill | map skill | valid | case-to-case std | phase sens. | flip amp. ratio | flip shift (rad) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BASE (v6 pooled, nominal inputs) | 0.0604 | 0.1028 | 0.416 | 0.949 | +0.462 | -0.0301 | 1.00 | 0.0256 | 0.0281 | 0.37 | -0.09 |
| A control | 0.0590 | 0.1025 | 0.410 | 0.948 | +0.488 | -0.0255 | 1.00 | 0.0271 | 0.0295 | 0.41 | +0.03 |
| W map loss x4 | 0.0588 | 0.1019 | 0.409 | 0.944 | +0.490 | -0.0138 | 1.00 | 0.0275 | 0.0278 | 0.37 | +0.55 |
| W map loss x4 (seed 1) | 0.0589 | 0.1019 | 0.404 | 0.943 | +0.489 | -0.0126 | 1.00 | 0.0229 | 0.0224 | 0.29 | +0.09 |
| B difference loss | 0.0590 | 0.1025 | 0.407 | 0.944 | +0.487 | -0.0240 | 1.00 | 0.0246 | 0.0230 | 0.21 | +0.30 |
| C variance matching | 0.0588 | 0.1030 | 0.404 | 0.952 | +0.490 | -0.0348 | 1.00 | 0.0312 | 0.0332 | 0.47 | -0.26 |
| D diff + var, Fisher-z | 0.0598 | 0.1034 | 0.409 | 0.947 | +0.473 | -0.0420 | 1.00 | 0.0270 | 0.0280 | 0.40 | -0.11 |
| C2 variance matching x30 | 0.0604 | 0.1028 | 0.416 | 0.949 | +0.462 | -0.0301 | 1.00 | 0.0256 | 0.0281 | 0.37 | -0.09 |
| C2 last state (variance matched) | 0.0623 | 0.1163 | 0.431 | 1.099 | +0.428 | -0.3201 | 1.00 | 0.0689 | 0.0814 | 1.22 | -0.64 |
| N noise pinned -10 dB | 0.0606 | 0.1032 | 0.421 | 0.955 | +0.460 | -0.0393 | 1.00 | 0.0310 | 0.0351 | 0.37 | +0.14 |
| E line noise | 0.0652 | 0.1033 | 0.446 | 0.956 | +0.373 | -0.0409 | 1.00 | 0.0252 | 0.0230 | 0.14 | -0.10 |
| F latents, seeds-only | 0.0667 | 0.1037 | 0.451 | 0.962 | +0.345 | -0.0495 | 1.00 | 0.0207 | 0.0208 | 0.18 | -0.28 |
| F latents, diagnostic | 0.0672 | 0.1042 | 0.456 | 0.966 | +0.335 | -0.0601 | 1.00 | 0.0238 | n/a | n/a | n/a |
| F2 latents (stabilised), seeds-only | 0.0659 | 0.1028 | 0.449 | 0.951 | +0.361 | -0.0302 | 1.00 | 0.0228 | 0.0133 | 0.14 | -0.81 |
| F2 latents (stabilised), diagnostic | 0.0644 | 0.1029 | 0.441 | 0.951 | +0.389 | -0.0324 | 1.00 | 0.0255 | n/a | n/a | n/a |
| LLᵀ (v5 reference) | 0.0562 | 0.0861 | 0.377 | 0.810 | +0.535 | +0.2774 | 1.00 | 0.0644 | 0.0763 | 0.98 | +0.54 |

Data: raw case-to-case std of the val maps 0.0998 (includes measurement noise; fair target 0.075).

## Learned calibration and training behaviour

| run | best step | gamma*P0 | input noise (dB) | seed level (dB) | pump jitter | pool weights R1/R2/R3 | line amp pump/seed | line phase pump/seed (rad) | ASE / white (dB photons) | median grad norm | s/step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A control | 2900 / 3000 | 50.01 | -35.7 | -29.2 | 0.0032 | 0.39 / 0.60 / 0.00 | - | - | - | 8.17 | 0.33 |
| W map loss x4 | 2900 / 3000 | 50.02 | -37.3 | -29.0 | 0.0030 | 0.40 / 0.60 / 0.00 | - | - | - | 11.5 | 0.32 |
| W map loss x4 (seed 1) | 2800 / 3000 | 49.94 | -37.0 | -28.7 | 0.0052 | 0.42 / 0.58 / 0.00 | - | - | - | 11.4 | 0.38 |
| B difference loss | 2400 / 3000 | 49.90 | -36.9 | -29.4 | 0.0033 | 0.39 / 0.60 / 0.01 | - | - | - | 9.05 | 0.32 |
| C variance matching | 2800 / 3000 | 50.05 | -36.2 | -29.5 | 0.0019 | 0.41 / 0.59 / 0.00 | - | - | - | 6.28 | 0.35 |
| D diff + var, Fisher-z | 2600 / 3000 | 50.00 | -37.0 | -29.6 | 0.0050 | 0.42 / 0.56 / 0.02 | - | - | - | 7.34 | 0.36 |
| C2 variance matching x30 | 0 / 3000 | 50.00 | -37.4 | -26.9 | 0.0033 | 0.39 / 0.60 / 0.01 | - | - | - | 10.2 | 0.36 |
| C2 last state (variance matched) | 3000 / 3000 | 49.97 | -40.9 | -30.9 | 0.0008 | 0.44 / 0.56 / 0.00 | - | - | - | 10.2 | 0.36 |
| N noise pinned -10 dB | 2900 / 3000 | 50.00 | -47.4 | -31.4 | 0.0055 | 0.43 / 0.57 / 0.00 | - | - | - | 8.59 | 0.32 |
| E line noise | 3000 / 3000 | 50.00 | -53.4 | -30.5 | 0.0019 | 0.44 / 0.56 / 0.00 | 0.026 / 0.011 | 0.013 / 0.015 | 18.7 / 11.5 | 15.7 | 0.32 |
| F latents, seeds-only | 100 / 3000 | 49.35 | -41.9 | -29.6 | 0.0031 | 0.50 / 0.49 / 0.00 | 0.011 / 0.011 | 0.010 / 0.009 | 31.5 / 32.7 | 4.42e+05 | 0.33 |
| F2 latents (stabilised), seeds-only | 2600 / 3000 | 49.89 | -54.9 | -31.4 | 0.0026 | 0.46 / 0.54 / 0.00 | 0.022 / 0.007 | 0.005 / 0.007 | 19.1 / 11.5 | 12.3 | 0.41 |

## Why flat maps win: size and pattern of the seed-specific part

Seed-specific part = map minus the train-mean map, off-diagonal pixels, pooled over the 70 val cases. Size = RMS of the model's part / RMS of the data's part. Pattern = correlation between the two. Off-diagonal skill = 2 x size x pattern - size^2; for a given pattern the best possible size equals the pattern correlation and the best skill is its square.

| model | size (model / data) | pattern correlation | off-diagonal skill | best skill this pattern allows |
|---|---|---|---|---|
| BASE | 0.29 | +0.169 | +0.015 | 0.028 |
| BASE, input noise -10 dB (S1b, no training) | 0.57 | +0.095 | -0.217 | 0.009 |
| BASE, input noise -20 dB (S1b, no training) | 0.97 | +0.052 | -0.841 | 0.003 |
| A control | 0.30 | +0.183 | +0.020 | 0.033 |
| W map loss x4 | 0.30 | +0.196 | +0.027 | 0.038 |
| W map loss x4 (seed 1) | 0.26 | +0.183 | +0.027 | 0.033 |
| B difference loss | 0.28 | +0.180 | +0.023 | 0.032 |
| C variance matching | 0.33 | +0.188 | +0.014 | 0.035 |
| D diff + var, Fisher-z | 0.30 | +0.182 | +0.018 | 0.033 |
| C2 variance matching x30 | 0.29 | +0.169 | +0.015 | 0.028 |
| C2 last state (variance matched) | 0.71 | +0.172 | -0.261 | 0.029 |
| N noise pinned -10 dB | 0.34 | +0.176 | +0.005 | 0.031 |
| E line noise | 0.29 | +0.141 | -0.001 | 0.020 |
| F latents, seeds-only | 0.26 | +0.118 | -0.006 | 0.014 |
| F latents, diagnostic | 0.28 | +0.117 | -0.014 | 0.014 |
| F2 latents (stabilised), seeds-only | 0.27 | +0.152 | +0.010 | 0.023 |
| F2 latents (stabilised), diagnostic | 0.29 | +0.159 | +0.009 | 0.025 |
| LLᵀ (seed 0) | 0.62 | +0.526 | +0.268 | 0.277 |

**S2 decision:** best candidate W with gain over (A) +0.0117 in val map skill (threshold +0.005) -> carried forward: **W**.

## Latent outliers (F2_s0): the 10 val cases with the largest inferred offsets

| case index | seeds (nm) | size (prior sd) | pump power | seed power | broadband noise | seed-pump phase | map RMSE seeds-only | map RMSE diagnostic |
|---|---|---|---|---|---|---|---|---|
| 55080 | 1552.56 / 1554.85 | 0.02 | +0.1% | -0.00 dB | +0.03 dB | +0.00 rad | 0.1055 | 0.1048 |
| 50531 | 1551.51 / 1551.91 | 0.02 | +0.1% | -0.00 dB | +0.03 dB | +0.00 rad | 0.0801 | 0.0792 |
| 57219 | 1553.47 / 1551.99 | 0.01 | +0.1% | -0.00 dB | +0.03 dB | +0.00 rad | 0.1106 | 0.1110 |
| 7385 | 1554.45 / 1552.38 | 0.01 | +0.0% | -0.00 dB | +0.03 dB | +0.00 rad | 0.0968 | 0.0975 |
| 10654 | 1553.72 / 1554.51 | 0.01 | +0.0% | -0.00 dB | +0.03 dB | +0.00 rad | 0.0993 | 0.1002 |
| 54307 | 1553.06 / 1554.92 | 0.01 | +0.0% | -0.00 dB | +0.03 dB | +0.00 rad | 0.1009 | 0.1013 |
| 44128 | 1555.02 / 1553.74 | 0.01 | +0.0% | -0.00 dB | +0.03 dB | -0.00 rad | 0.1297 | 0.1299 |
| 18888 | 1555.32 / 1551.98 | 0.01 | +0.0% | -0.00 dB | +0.03 dB | +0.00 rad | 0.0796 | 0.0783 |
| 11384 | 1553.28 / 1553.61 | 0.01 | +0.0% | -0.00 dB | +0.03 dB | +0.00 rad | 0.0905 | 0.0900 |
| 50978 | 1552.44 / 1553.03 | 0.01 | +0.0% | -0.00 dB | +0.02 dB | +0.00 rad | 0.0768 | 0.0771 |

RMS of the inferred offsets over all 70 val cases, in prior standard deviations (pump power, seed power, noise, phase): 0.01, 0.00, 0.01, 0.00.

## FINAL: test (200) and band set (1,000), scored once (2026-11-15 17:29:49 - 2026-11-15 17:44:58; 1024 shots, noise seed 2025)

| model | test spec | test map [95% CI] | test map skill | band spec | band map [95% CI] | band map skill | valid (band) | case std test / band |
|---|---|---|---|---|---|---|---|---|
| BASE (v6 pooled, nominal inputs) | 0.0596 | 0.0952 [0.0923, 0.0979] | -0.027 | 0.0598 | 0.0885 [0.0873, 0.0896] | -0.011 | 1.00 | 0.026 / 0.026 |
| A control | 0.0590 | 0.0950 [0.0921, 0.0977] | -0.021 | 0.0585 | 0.0880 [0.0869, 0.0891] | -0.000 | 1.00 | 0.028 / 0.027 |
| W map loss x4 | 0.0593 | 0.0944 [0.0915, 0.0971] | -0.008 | 0.0584 | 0.0874 [0.0863, 0.0885] | +0.012 | 1.00 | 0.028 / 0.027 |
| B difference loss | 0.0608 | 0.0950 [0.0921, 0.0977] | -0.022 | 0.0601 | 0.0882 [0.0871, 0.0892] | -0.005 | 1.00 | 0.025 / 0.024 |
| C variance matching | 0.0601 | 0.0954 [0.0926, 0.0982] | -0.031 | 0.0595 | 0.0885 [0.0874, 0.0896] | -0.011 | 1.00 | 0.032 / 0.031 |
| D diff + var, Fisher-z | 0.0611 | 0.0959 [0.0930, 0.0986] | -0.041 | 0.0611 | 0.0889 [0.0877, 0.0899] | -0.020 | 1.00 | 0.028 / 0.027 |
| E line noise | 0.0670 | 0.0957 [0.0927, 0.0983] | -0.036 | 0.0642 | 0.0886 [0.0875, 0.0897] | -0.014 | 1.00 | 0.026 / 0.025 |
| F2 latents (stabilised), seeds-only | 0.0677 | 0.0951 [0.0921, 0.0976] | -0.023 | 0.0662 | 0.0884 [0.0873, 0.0894] | -0.009 | 1.00 | 0.023 / 0.022 |
| LLᵀ (v5 reference, 3-seed mean, from the v5 scoring) | 0.0597 | 0.0815 [0.0787, 0.0842] | +0.248 | 0.0692 | 0.0819 [0.0808, 0.0830] | +0.134 | 1.00 | - |

Raw case-to-case std of the measured maps: test 0.092, band 0.084.

### Paired differences vs BASE (RMSE difference, bootstrap 95% interval over cases; negative = better than BASE)

| model | test spec | test map | band spec | band map |
|---|---|---|---|---|
| A_s0 | -0.0006 [-0.0012, -0.0001] | -0.0003 [-0.0004, -0.0001] | -0.0014 [-0.0017, -0.0011] | -0.0005 [-0.0006, -0.0004] |
| W_s0 | -0.0003 [-0.0010, +0.0005] | -0.0009 [-0.0011, -0.0007] | -0.0014 [-0.0018, -0.0011] | -0.0010 [-0.0012, -0.0009] |
| B_s0 | +0.0012 [+0.0003, +0.0021] | -0.0002 [-0.0004, -0.0000] | +0.0003 [-0.0002, +0.0008] | -0.0003 [-0.0004, -0.0002] |
| C_s0 | +0.0005 [-0.0003, +0.0013] | +0.0002 [-0.0000, +0.0004] | -0.0003 [-0.0008, +0.0001] | -0.0000 [-0.0002, +0.0001] |
| D_s0 | +0.0015 [+0.0004, +0.0026] | +0.0006 [+0.0004, +0.0009] | +0.0013 [+0.0007, +0.0019] | +0.0004 [+0.0003, +0.0005] |
| E_s0 | +0.0074 [+0.0058, +0.0092] | +0.0004 [+0.0000, +0.0008] | +0.0044 [+0.0035, +0.0053] | +0.0001 [-0.0001, +0.0003] |
| F2_s0 | +0.0081 [+0.0063, +0.0099] | -0.0002 [-0.0007, +0.0003] | +0.0064 [+0.0054, +0.0074] | -0.0001 [-0.0003, +0.0001] |

### Paired differences vs LLᵀ (3-seed mean) (RMSE difference, bootstrap 95% interval over cases; negative = better than LLᵀ (3-seed mean))

| model | test spec | test map | band spec | band map |
|---|---|---|---|---|
| BASE | -0.0001 [-0.0025, +0.0025] | +0.0137 [+0.0120, +0.0154] | -0.0093 [-0.0107, -0.0080] | +0.0066 [+0.0060, +0.0072] |
| A_s0 | -0.0007 [-0.0032, +0.0018] | +0.0135 [+0.0118, +0.0151] | -0.0107 [-0.0120, -0.0095] | +0.0061 [+0.0055, +0.0067] |
| W_s0 | -0.0003 [-0.0029, +0.0022] | +0.0129 [+0.0111, +0.0145] | -0.0108 [-0.0120, -0.0096] | +0.0056 [+0.0049, +0.0062] |
| B_s0 | +0.0011 [-0.0013, +0.0034] | +0.0135 [+0.0118, +0.0151] | -0.0091 [-0.0103, -0.0079] | +0.0063 [+0.0057, +0.0069] |
| C_s0 | +0.0004 [-0.0020, +0.0029] | +0.0139 [+0.0122, +0.0156] | -0.0097 [-0.0109, -0.0085] | +0.0066 [+0.0060, +0.0072] |
| D_s0 | +0.0014 [-0.0010, +0.0038] | +0.0144 [+0.0127, +0.0160] | -0.0081 [-0.0094, -0.0068] | +0.0070 [+0.0064, +0.0076] |
| E_s0 | +0.0074 [+0.0046, +0.0102] | +0.0141 [+0.0124, +0.0158] | -0.0049 [-0.0063, -0.0036] | +0.0067 [+0.0061, +0.0074] |
| F2_s0 | +0.0080 [+0.0055, +0.0108] | +0.0136 [+0.0118, +0.0152] | -0.0029 [-0.0042, -0.0016] | +0.0065 [+0.0059, +0.0071] |

