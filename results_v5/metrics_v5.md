# v5 metrics

Units: spectra on the v1–v4 global scale, maps as (r + 1)/2. Skill = 1 − (RMSE / RMSE of the train-mean predictor)². VRMSE as in The Well; maps off-diagonal, |i − j| > 4. Valid = share of maps with min eigenvalue ≥ −1e-3. "±" is the standard deviation across seeds; square brackets are bootstrap 95% intervals over cases (1,000 resamples) of the seed-averaged error.

## Selection set: non-band val (70 cases)

| model | seeds | spec RMSE | map RMSE | map skill | valid | best step |
|---|---|---|---|---|---|---|
| LLᵀ reference (no index) | 3 | 0.0562 ± 0.0013 | 0.0861 ± 0.0004 | +0.277 ± +0.006 | 1.00 | 750, 750, 1000 |
| LLᵀ + drift spline g(n) | 3 | 0.0521 ± 0.0011 | 0.0843 ± 0.0010 | +0.307 ± +0.016 | 1.00 | 750, 750, 4250 |
| LLᵀ at 300 cases | 3 | 0.0715 ± 0.0013 | 0.0987 ± 0.0001 | +0.052 ± +0.002 | 1.00 | 50, 50, 100 |
| (a) single route, 77 layers | 3 | 0.0646 ± 0.0025 | 0.1037 ± 0.0008 | -0.048 ± +0.017 | 1.00 | 3000, 2900, 3000 |
| (b1) three routes | 3 | 0.0760 ± 0.0097 | 0.1046 ± 0.0010 | -0.067 ± +0.020 | 1.00 | 3000, 2600, 2700 |
| (b2) three routes + gates | 3 | 0.0630 ± 0.0026 | 0.1031 ± 0.0008 | -0.037 ± +0.016 | 1.00 | 2900, 2900, 3000 |
| (c) shot splitting on (a) | 3 | 0.0704 ± 0.0086 | 0.1051 ± 0.0007 | -0.077 ± +0.014 | 1.00 | 2700, 3000, 2900 |
| (d) b2, shared parameters | 2 | 0.0851 ± 0.0007 | 0.1167 ± 0.0004 | -0.328 ± +0.008 | 1.00 | 2900, 700 |
| (e) b2, no ΔL | 2 | 0.0642 ± 0.0036 | 0.1032 ± 0.0009 | -0.039 ± +0.018 | 1.00 | 2900, 2900 |
| (a) at 300 cases | 2 | 0.0725 ± 0.0022 | 0.1052 ± 0.0001 | -0.076 ± +0.002 | 1.00 | 2900, 1800 |
| (b2) at 300 cases | 2 | 0.0759 ± 0.0057 | 0.1053 ± 0.0006 | -0.079 ± +0.013 | 1.00 | 3000, 2800 |
| (b2) κ = 0.01 | 1 | 0.0655 | 0.1039 | -0.054 | 1.00 | 3000 |
| (b2) κ = 1 | 1 | 0.0681 | 0.1050 | -0.075 | 1.00 | 2800 |
| (b1) + data loss on the fine route alone (extra) | 1 | 0.0684 | 0.1036 | -0.046 | 1.00 | 2900 |
| (c) splits at 135 m and 255 m (extra) | 1 | 0.0669 | 0.1045 | -0.065 | 1.00 | 3000 |

## Training behaviour of the physics arms

| arm | seeds | grad norm median | steps with ‖g‖ > 1e3 | skipped steps | chaos (output) | chaos per route | s / step | peak GPU memory | minutes / run |
|---|---|---|---|---|---|---|---|---|---|
| (a) single route, 77 layers | 3 | 5.7 ± 0.0 | 0.00% | 0 | 3.22 ± 0.52 | — | 0.29 | 4.5 GB | 15 |
| (b1) three routes | 3 | 533.6 ± 909.9 | 19.67% | 0 | 4.32 ± 3.70 | 4.44 / 1.75 / 1.23 | 0.39 | 10.8 GB | 22 |
| (b2) three routes + gates | 3 | 5.9 ± 0.4 | 0.00% | 0 | 3.16 ± 0.09 | 3.22 / 2.48 / 2.34 | 0.41 | 11.4 GB | 23 |
| (c) shot splitting on (a) | 3 | 5.1 ± 0.2 | 0.03% | 0 | 2.83 ± 0.18 | — | 0.31 | 4.7 GB | 17 |
| (d) b2, shared parameters | 2 | 729145.3 ± 989445.5 | 81.55% | 0 | 5.91 ± 3.99 | 5.88 / 6.25 / 6.44 | 0.39 | 12.8 GB | 22 |
| (e) b2, no ΔL | 2 | 5.5 ± 0.5 | 0.12% | 0 | 3.19 ± 0.03 | 3.24 / 2.42 / 2.35 | 0.37 | 11.4 GB | 21 |
| (a) at 300 cases | 2 | 7.0 ± 0.7 | 0.00% | 0 | 2.98 ± 0.19 | — | 0.30 | 4.4 GB | 16 |
| (b2) at 300 cases | 2 | 7.8 ± 0.8 | 0.00% | 0 | 3.21 ± 0.41 | 3.30 / 1.81 / 2.23 | 0.38 | 11.4 GB | 22 |
| (b2) κ = 0.01 | 1 | 5.3 | 0.10% | 0 | 2.34 | 2.40 / 2.16 / 1.51 | 0.38 | 11.4 GB | 22 |
| (b2) κ = 1 | 1 | 6.5 | 0.00% | 0 | 2.93 | 3.00 / 2.09 / 2.17 | 0.37 | 11.4 GB | 21 |
| (b1) + data loss on the fine route alone (extra) | 1 | 14.4 | 0.00% | 0 | 2.85 | 2.86 / 2.26 / 1.37 | 0.36 | 10.8 GB | 21 |
| (c) splits at 135 m and 255 m (extra) | 1 | 5.4 | 0.00% | 0 | 3.02 | — | 0.30 | 5.3 GB | 16 |

## Learned shared calibration (seed means; start: γP0 49.99 /km, noise −37.4 dB, seed −25 dB, jitter 0.3%)

| arm | γP0 (/km) | input noise (dB) | seed level (dB) | pump jitter | detector blur (nm) | detector noise |
|---|---|---|---|---|---|---|
| (a) single route, 77 layers | 50.01 | -38.5 | -26.0 | 0.40% | 0.397 | 0.031 |
| (b1) three routes | 50.55 | -34.5 | -28.9 | 0.52% | 0.390 | 0.027 |
| (b2) three routes + gates | 50.00 | -39.0 | -26.4 | 0.20% | 0.395 | 0.031 |
| (c) shot splitting on (a) | 49.98 | -36.4 | -29.1 | 0.36% | 0.399 | 0.053 |
| (d) b2, shared parameters | 53.88 | -30.7 | -26.1 | 0.37% | 0.540 | 0.097 |
| (e) b2, no ΔL | 50.01 | -38.7 | -26.3 | 0.24% | 0.396 | 0.032 |
| (a) at 300 cases | 50.02 | -36.7 | -25.5 | 0.17% | 0.384 | 0.054 |
| (b2) at 300 cases | 50.00 | -35.0 | -26.6 | 0.30% | 0.366 | 0.053 |
| (b2) κ = 0.01 | 50.01 | -37.4 | -26.3 | 0.47% | 0.402 | 0.031 |
| (b2) κ = 1 | 50.09 | -37.6 | -26.3 | 1.00% | 0.419 | 0.034 |
| (b1) + data loss on the fine route alone (extra) | 49.95 | -37.5 | -25.7 | 1.31% | 0.367 | 0.027 |
| (c) splits at 135 m and 255 m (extra) | 49.96 | -38.6 | -25.9 | 0.27% | 0.404 | 0.039 |

## Standard test set (200 cases, 55 of them band cases)

| model | seeds | spec RMSE | map RMSE | map VRMSE | spec skill | map skill | valid |
|---|---|---|---|---|---|---|---|
| train-mean predictor | — | 0.0866 | 0.0940 | 0.944 | 0 | 0 | 1.00 |
| LLᵀ reference (no index) | 3 | 0.0597 ± 0.0005 [0.0570, 0.0623] | 0.0815 ± 0.0008 [0.0787, 0.0842] | 0.824 | +0.526 | +0.248 | 1.00 |
| LLᵀ + drift spline g(n) | 3 | 0.0577 ± 0.0003 [0.0545, 0.0610] | 0.0812 ± 0.0006 [0.0785, 0.0839] | 0.818 | +0.557 | +0.253 | 1.00 |
| (a) single route, 77 layers | 3 | 0.0636 ± 0.0017 [0.0608, 0.0665] | 0.0961 ± 0.0005 [0.0932, 0.0987] | 0.940 | +0.460 | -0.046 | 1.00 |
| (b1) three routes | 3 | 0.0816 ± 0.0156 [0.0799, 0.0854] | 0.0980 ± 0.0014 [0.0953, 0.1005] | 0.963 | +0.092 | -0.087 | 1.00 |
| (b2) three routes + gates | 3 | 0.0621 ± 0.0026 [0.0592, 0.0648] | 0.0956 ± 0.0007 [0.0926, 0.0982] | 0.933 | +0.486 | -0.034 | 1.00 |
| (c) shot splitting on (a) | 3 | 0.0726 ± 0.0170 [0.0715, 0.0766] | 0.0977 ± 0.0015 [0.0948, 0.1003] | 0.957 | +0.272 | -0.081 | 1.00 |
| (d) b2, shared parameters | 2 | 0.0905 ± 0.0022 [0.0876, 0.0935] | 0.1102 ± 0.0002 [0.1076, 0.1126] | 1.026 | -0.091 | -0.375 | 1.00 |
| (e) b2, no ΔL | 2 | 0.0636 ± 0.0023 [0.0607, 0.0665] | 0.0957 ± 0.0007 [0.0929, 0.0983] | 0.935 | +0.461 | -0.038 | 1.00 |
| (a) at 300 cases | 2 | 0.0721 ± 0.0011 [0.0691, 0.0755] | 0.0979 ± 0.0002 [0.0951, 0.1003] | 0.958 | +0.307 | -0.083 | 1.00 |
| (b2) at 300 cases | 2 | 0.0777 ± 0.0070 [0.0747, 0.0812] | 0.0983 ± 0.0006 [0.0956, 0.1008] | 0.961 | +0.193 | -0.092 | 1.00 |
| LLᵀ at 300 cases | 3 | 0.0738 ± 0.0013 [0.0703, 0.0772] | 0.0925 ± 0.0005 [0.0896, 0.0952] | 0.932 | +0.275 | +0.033 | 1.00 |
| (b2) κ = 0.01 | 1 | 0.0636 [0.0608, 0.0666] | 0.0964 [0.0935, 0.0989] | 0.941 | +0.460 | -0.051 | 1.00 |
| (b2) κ = 1 | 1 | 0.0688 [0.0656, 0.0724] | 0.0977 [0.0949, 0.1003] | 0.955 | +0.368 | -0.082 | 1.00 |
| (b1) + data loss on the fine route alone (extra) | 1 | 0.0652 [0.0622, 0.0679] | 0.0960 [0.0931, 0.0985] | 0.938 | +0.434 | -0.042 | 1.00 |
| (c) splits at 135 m and 255 m (extra) | 1 | 0.0642 [0.0613, 0.0673] | 0.0973 [0.0944, 0.0998] | 0.950 | +0.451 | -0.071 | 1.00 |

## Bonus band set (1000 band cases; either seed above 1555.55 nm, never trained on)

| model | seeds | spec RMSE | map RMSE | map VRMSE | spec skill | map skill | valid |
|---|---|---|---|---|---|---|---|
| train-mean predictor | — | 0.0860 | 0.0880 | 0.934 | 0 | 0 | 1.00 |
| LLᵀ reference (no index) | 3 | 0.0692 ± 0.0011 [0.0678, 0.0707] | 0.0819 ± 0.0011 [0.0808, 0.0830] | 0.877 | +0.353 | +0.134 | 1.00 |
| LLᵀ + drift spline g(n) | 3 | 0.0693 ± 0.0027 [0.0678, 0.0709] | 0.0817 ± 0.0017 [0.0806, 0.0829] | 0.874 | +0.350 | +0.137 | 1.00 |
| (a) single route, 77 layers | 3 | 0.0640 ± 0.0033 [0.0629, 0.0654] | 0.0898 ± 0.0006 [0.0886, 0.0908] | 0.924 | +0.444 | -0.041 | 1.00 |
| (b1) three routes | 3 | 0.0817 ± 0.0178 [0.0817, 0.0844] | 0.0919 ± 0.0024 [0.0909, 0.0929] | 0.953 | +0.067 | -0.091 | 1.00 |
| (b2) three routes + gates | 3 | 0.0617 ± 0.0011 [0.0606, 0.0630] | 0.0890 ± 0.0007 [0.0879, 0.0900] | 0.916 | +0.485 | -0.023 | 1.00 |
| (c) shot splitting on (a) | 3 | 0.0722 ± 0.0198 [0.0728, 0.0752] | 0.0909 ± 0.0024 [0.0898, 0.0920] | 0.938 | +0.258 | -0.068 | 1.00 |
| (d) b2, shared parameters | 2 | 0.0903 ± 0.0026 [0.0888, 0.0918] | 0.1049 ± 0.0004 [0.1039, 0.1059] | 1.024 | -0.104 | -0.423 | 1.00 |
| (e) b2, no ΔL | 2 | 0.0641 ± 0.0003 [0.0628, 0.0656] | 0.0895 ± 0.0005 [0.0884, 0.0905] | 0.921 | +0.444 | -0.034 | 1.00 |
| (a) at 300 cases | 2 | 0.0740 ± 0.0005 [0.0726, 0.0755] | 0.0918 ± 0.0003 [0.0907, 0.0928] | 0.947 | +0.258 | -0.083 | 1.00 |
| (b2) at 300 cases | 2 | 0.0806 ± 0.0066 [0.0791, 0.0824] | 0.0926 ± 0.0004 [0.0915, 0.0936] | 0.954 | +0.118 | -0.102 | 1.00 |
| LLᵀ at 300 cases | 3 | 0.0769 ± 0.0027 [0.0753, 0.0786] | 0.0890 ± 0.0015 [0.0878, 0.0902] | 0.950 | +0.200 | -0.018 | 1.00 |
| (b2) κ = 0.01 | 1 | 0.0617 [0.0606, 0.0629] | 0.0897 [0.0886, 0.0907] | 0.922 | +0.485 | -0.039 | 1.00 |
| (b2) κ = 1 | 1 | 0.0669 [0.0657, 0.0682] | 0.0914 [0.0903, 0.0924] | 0.940 | +0.394 | -0.078 | 1.00 |
| (b1) + data loss on the fine route alone (extra) | 1 | 0.0621 [0.0610, 0.0633] | 0.0891 [0.0880, 0.0902] | 0.916 | +0.478 | -0.026 | 1.00 |
| (c) splits at 135 m and 255 m (extra) | 1 | 0.0639 [0.0626, 0.0653] | 0.0905 [0.0894, 0.0915] | 0.930 | +0.448 | -0.058 | 1.00 |

## Standard test set split by band membership (seed means)

| model | non-band 145: spec | map | map skill | band 55: spec | map | map skill |
|---|---|---|---|---|---|---|
| LLᵀ reference (no index) | 0.0565 | 0.0815 | +0.267 | 0.0673 | 0.0815 | +0.192 |
| LLᵀ + drift spline g(n) | 0.0530 | 0.0811 | +0.275 | 0.0685 | 0.0817 | +0.188 |
| (a) single route, 77 layers | 0.0612 | 0.0976 | -0.050 | 0.0697 | 0.0922 | -0.034 |
| (b1) three routes | 0.0784 | 0.0993 | -0.087 | 0.0892 | 0.0945 | -0.087 |
| (b2) three routes + gates | 0.0603 | 0.0972 | -0.042 | 0.0665 | 0.0911 | -0.011 |
| (c) shot splitting on (a) | 0.0706 | 0.0992 | -0.086 | 0.0776 | 0.0936 | -0.067 |
| (d) b2, shared parameters | 0.0870 | 0.1112 | -0.364 | 0.0990 | 0.1075 | -0.407 |
| (e) b2, no ΔL | 0.0608 | 0.0973 | -0.043 | 0.0703 | 0.0916 | -0.022 |
| (a) at 300 cases | 0.0694 | 0.0993 | -0.086 | 0.0790 | 0.0941 | -0.075 |
| (b2) at 300 cases | 0.0741 | 0.0997 | -0.094 | 0.0862 | 0.0946 | -0.087 |
| LLᵀ at 300 cases | 0.0702 | 0.0930 | +0.049 | 0.0824 | 0.0914 | -0.016 |
| (b2) κ = 0.01 | 0.0625 | 0.0980 | -0.059 | 0.0665 | 0.0918 | -0.026 |
| (b2) κ = 1 | 0.0659 | 0.0990 | -0.081 | 0.0761 | 0.0943 | -0.083 |
| (b1) + data loss on the fine route alone (extra) | 0.0639 | 0.0976 | -0.050 | 0.0685 | 0.0916 | -0.021 |
| (c) splits at 135 m and 255 m (extra) | 0.0617 | 0.0989 | -0.078 | 0.0702 | 0.0929 | -0.050 |

## Paired differences (same resampled cases; negative = first model better)

| comparison | set | Δ spec RMSE [95%] | Δ map RMSE [95%] |
|---|---|---|---|
| (a) single route, 77 layers − (a) at 300 cases | band | -0.0099 [-0.0109, -0.0090] | -0.0021 [-0.0022, -0.0019] |
| (b1) three routes − (a) at 300 cases | band | +0.0090 [+0.0081, +0.0099] | +0.0001 [-0.0000, +0.0002] |
| (b1) + data loss on the fine route alone (extra) − (a) at 300 cases | band | -0.0119 [-0.0130, -0.0109] | -0.0027 [-0.0029, -0.0025] |
| (b2) at 300 cases − (a) at 300 cases | band | +0.0067 [+0.0058, +0.0076] | +0.0008 [+0.0007, +0.0009] |
| (b2) three routes + gates − (a) at 300 cases | band | -0.0123 [-0.0134, -0.0113] | -0.0028 [-0.0030, -0.0026] |
| (b2) κ = 0.01 − (a) at 300 cases | band | -0.0124 [-0.0133, -0.0114] | -0.0021 [-0.0023, -0.0020] |
| (b2) κ = 1 − (a) at 300 cases | band | -0.0071 [-0.0079, -0.0063] | -0.0005 [-0.0006, -0.0003] |
| (c) splits at 135 m and 255 m (extra) − (a) at 300 cases | band | -0.0102 [-0.0112, -0.0092] | -0.0013 [-0.0015, -0.0011] |
| (c) shot splitting on (a) − (a) at 300 cases | band | +0.0000 [-0.0008, +0.0008] | -0.0009 [-0.0010, -0.0007] |
| (d) b2, shared parameters − (a) at 300 cases | band | +0.0163 [+0.0151, +0.0175] | +0.0131 [+0.0128, +0.0134] |
| (e) b2, no ΔL − (a) at 300 cases | band | -0.0099 [-0.0108, -0.0090] | -0.0024 [-0.0025, -0.0022] |
| LLᵀ + drift spline g(n) − (a) at 300 cases | band | -0.0047 [-0.0064, -0.0031] | -0.0101 [-0.0107, -0.0094] |
| LLᵀ reference (no index) − (a) at 300 cases | band | -0.0048 [-0.0064, -0.0033] | -0.0099 [-0.0106, -0.0093] |
| LLᵀ at 300 cases − (a) at 300 cases | band | +0.0029 [+0.0015, +0.0043] | -0.0028 [-0.0032, -0.0024] |
| (a) single route, 77 layers − (a) at 300 cases | test | -0.0085 [-0.0104, -0.0066] | -0.0018 [-0.0021, -0.0014] |
| (b1) three routes − (a) at 300 cases | test | +0.0104 [+0.0082, +0.0131] | +0.0001 [-0.0002, +0.0004] |
| (b1) + data loss on the fine route alone (extra) − (a) at 300 cases | test | -0.0070 [-0.0090, -0.0049] | -0.0020 [-0.0024, -0.0016] |
| (b2) at 300 cases − (a) at 300 cases | test | +0.0057 [+0.0041, +0.0074] | +0.0004 [+0.0002, +0.0006] |
| (b2) three routes + gates − (a) at 300 cases | test | -0.0100 [-0.0121, -0.0080] | -0.0024 [-0.0028, -0.0020] |
| (b2) κ = 0.01 − (a) at 300 cases | test | -0.0085 [-0.0104, -0.0065] | -0.0016 [-0.0020, -0.0012] |
| (b2) κ = 1 − (a) at 300 cases | test | -0.0033 [-0.0052, -0.0012] | -0.0002 [-0.0005, +0.0002] |
| (c) splits at 135 m and 255 m (extra) − (a) at 300 cases | test | -0.0080 [-0.0099, -0.0059] | -0.0007 [-0.0011, -0.0002] |
| (c) shot splitting on (a) − (a) at 300 cases | test | +0.0018 [-0.0001, +0.0039] | -0.0002 [-0.0005, +0.0001] |
| (d) b2, shared parameters − (a) at 300 cases | test | +0.0183 [+0.0157, +0.0213] | +0.0123 [+0.0117, +0.0129] |
| (e) b2, no ΔL − (a) at 300 cases | test | -0.0086 [-0.0105, -0.0064] | -0.0022 [-0.0025, -0.0018] |
| LLᵀ + drift spline g(n) − (a) at 300 cases | test | -0.0145 [-0.0177, -0.0112] | -0.0167 [-0.0184, -0.0150] |
| LLᵀ reference (no index) − (a) at 300 cases | test | -0.0125 [-0.0157, -0.0093] | -0.0164 [-0.0181, -0.0146] |
| LLᵀ at 300 cases − (a) at 300 cases | test | +0.0016 [-0.0011, +0.0046] | -0.0054 [-0.0062, -0.0045] |
| (a) at 300 cases − (a) single route, 77 layers | band | +0.0099 [+0.0090, +0.0109] | +0.0021 [+0.0019, +0.0022] |
| (b1) three routes − (a) single route, 77 layers | band | +0.0189 [+0.0178, +0.0200] | +0.0022 [+0.0020, +0.0024] |
| (b1) + data loss on the fine route alone (extra) − (a) single route, 77 layers | band | -0.0020 [-0.0027, -0.0014] | -0.0006 [-0.0008, -0.0005] |
| (b2) at 300 cases − (a) single route, 77 layers | band | +0.0166 [+0.0154, +0.0180] | +0.0029 [+0.0027, +0.0031] |
| (b2) three routes + gates − (a) single route, 77 layers | band | -0.0024 [-0.0028, -0.0021] | -0.0008 [-0.0009, -0.0007] |
| (b2) κ = 0.01 − (a) single route, 77 layers | band | -0.0024 [-0.0031, -0.0018] | -0.0001 [-0.0002, +0.0000] |
| (b2) κ = 1 − (a) single route, 77 layers | band | +0.0028 [+0.0023, +0.0033] | +0.0016 [+0.0015, +0.0018] |
| (c) splits at 135 m and 255 m (extra) − (a) single route, 77 layers | band | -0.0002 [-0.0008, +0.0003] | +0.0007 [+0.0006, +0.0009] |
| (c) shot splitting on (a) − (a) single route, 77 layers | band | +0.0099 [+0.0091, +0.0107] | +0.0012 [+0.0011, +0.0013] |
| (d) b2, shared parameters − (a) single route, 77 layers | band | +0.0262 [+0.0249, +0.0275] | +0.0152 [+0.0148, +0.0155] |
| (e) b2, no ΔL − (a) single route, 77 layers | band | +0.0000 [-0.0004, +0.0004] | -0.0003 [-0.0004, -0.0002] |
| LLᵀ + drift spline g(n) − (a) single route, 77 layers | band | +0.0052 [+0.0036, +0.0067] | -0.0080 [-0.0087, -0.0074] |
| LLᵀ reference (no index) − (a) single route, 77 layers | band | +0.0051 [+0.0037, +0.0064] | -0.0079 [-0.0085, -0.0073] |
| LLᵀ at 300 cases − (a) single route, 77 layers | band | +0.0128 [+0.0115, +0.0141] | -0.0007 [-0.0012, -0.0003] |
| (a) at 300 cases − (a) single route, 77 layers | test | +0.0085 [+0.0066, +0.0104] | +0.0018 [+0.0014, +0.0021] |
| (b1) three routes − (a) single route, 77 layers | test | +0.0189 [+0.0164, +0.0215] | +0.0019 [+0.0015, +0.0023] |
| (b1) + data loss on the fine route alone (extra) − (a) single route, 77 layers | test | +0.0015 [+0.0003, +0.0026] | -0.0002 [-0.0004, +0.0001] |
| (b2) at 300 cases − (a) single route, 77 layers | test | +0.0142 [+0.0120, +0.0165] | +0.0022 [+0.0018, +0.0026] |
| (b2) three routes + gates − (a) single route, 77 layers | test | -0.0015 [-0.0023, -0.0008] | -0.0006 [-0.0008, -0.0004] |
| (b2) κ = 0.01 − (a) single route, 77 layers | test | -0.0000 [-0.0013, +0.0012] | +0.0002 [-0.0000, +0.0005] |
| (b2) κ = 1 − (a) single route, 77 layers | test | +0.0052 [+0.0039, +0.0067] | +0.0016 [+0.0013, +0.0019] |
| (c) splits at 135 m and 255 m (extra) − (a) single route, 77 layers | test | +0.0005 [-0.0007, +0.0018] | +0.0011 [+0.0008, +0.0014] |
| (c) shot splitting on (a) − (a) single route, 77 layers | test | +0.0103 [+0.0085, +0.0120] | +0.0016 [+0.0014, +0.0018] |
| (d) b2, shared parameters − (a) single route, 77 layers | test | +0.0268 [+0.0239, +0.0298] | +0.0141 [+0.0135, +0.0148] |
| (e) b2, no ΔL − (a) single route, 77 layers | test | -0.0001 [-0.0009, +0.0009] | -0.0004 [-0.0006, -0.0002] |
| LLᵀ + drift spline g(n) − (a) single route, 77 layers | test | -0.0060 [-0.0087, -0.0030] | -0.0149 [-0.0166, -0.0133] |
| LLᵀ reference (no index) − (a) single route, 77 layers | test | -0.0040 [-0.0066, -0.0013] | -0.0146 [-0.0163, -0.0128] |
| LLᵀ at 300 cases − (a) single route, 77 layers | test | +0.0101 [+0.0077, +0.0126] | -0.0036 [-0.0044, -0.0027] |
| (a) at 300 cases − (b1) three routes | band | -0.0090 [-0.0099, -0.0081] | -0.0001 [-0.0002, +0.0000] |
| (a) single route, 77 layers − (b1) three routes | band | -0.0189 [-0.0200, -0.0178] | -0.0022 [-0.0024, -0.0020] |
| (b1) + data loss on the fine route alone (extra) − (b1) three routes | band | -0.0209 [-0.0221, -0.0198] | -0.0028 [-0.0030, -0.0026] |
| (b2) at 300 cases − (b1) three routes | band | -0.0023 [-0.0031, -0.0015] | +0.0007 [+0.0006, +0.0008] |
| (b2) three routes + gates − (b1) three routes | band | -0.0213 [-0.0225, -0.0201] | -0.0029 [-0.0031, -0.0027] |
| (b2) κ = 0.01 − (b1) three routes | band | -0.0214 [-0.0225, -0.0202] | -0.0023 [-0.0025, -0.0021] |
| (b2) κ = 1 − (b1) three routes | band | -0.0161 [-0.0171, -0.0150] | -0.0006 [-0.0007, -0.0004] |
| (c) splits at 135 m and 255 m (extra) − (b1) three routes | band | -0.0192 [-0.0203, -0.0179] | -0.0014 [-0.0016, -0.0012] |
| (c) shot splitting on (a) − (b1) three routes | band | -0.0090 [-0.0095, -0.0085] | -0.0010 [-0.0011, -0.0008] |
| (d) b2, shared parameters − (b1) three routes | band | +0.0073 [+0.0069, +0.0078] | +0.0130 [+0.0128, +0.0133] |
| (e) b2, no ΔL − (b1) three routes | band | -0.0189 [-0.0200, -0.0178] | -0.0025 [-0.0027, -0.0023] |
| LLᵀ + drift spline g(n) − (b1) three routes | band | -0.0137 [-0.0154, -0.0121] | -0.0102 [-0.0108, -0.0095] |
| LLᵀ reference (no index) − (b1) three routes | band | -0.0138 [-0.0154, -0.0123] | -0.0100 [-0.0107, -0.0094] |
| LLᵀ at 300 cases − (b1) three routes | band | -0.0061 [-0.0074, -0.0047] | -0.0029 [-0.0033, -0.0025] |
| (a) at 300 cases − (b1) three routes | test | -0.0104 [-0.0131, -0.0082] | -0.0001 [-0.0004, +0.0002] |
| (a) single route, 77 layers − (b1) three routes | test | -0.0189 [-0.0215, -0.0164] | -0.0019 [-0.0023, -0.0015] |
| (b1) + data loss on the fine route alone (extra) − (b1) three routes | test | -0.0174 [-0.0203, -0.0150] | -0.0020 [-0.0024, -0.0017] |
| (b2) at 300 cases − (b1) three routes | test | -0.0047 [-0.0069, -0.0029] | +0.0003 [+0.0001, +0.0006] |
| (b2) three routes + gates − (b1) three routes | test | -0.0204 [-0.0232, -0.0179] | -0.0024 [-0.0029, -0.0020] |
| (b2) κ = 0.01 − (b1) three routes | test | -0.0189 [-0.0215, -0.0164] | -0.0017 [-0.0021, -0.0012] |
| (b2) κ = 1 − (b1) three routes | test | -0.0137 [-0.0162, -0.0112] | -0.0003 [-0.0006, +0.0001] |
| (c) splits at 135 m and 255 m (extra) − (b1) three routes | test | -0.0184 [-0.0209, -0.0160] | -0.0007 [-0.0012, -0.0003] |
| (c) shot splitting on (a) − (b1) three routes | test | -0.0086 [-0.0097, -0.0076] | -0.0003 [-0.0006, -0.0000] |
| (d) b2, shared parameters − (b1) three routes | test | +0.0079 [+0.0069, +0.0089] | +0.0122 [+0.0118, +0.0127] |
| (e) b2, no ΔL − (b1) three routes | test | -0.0190 [-0.0214, -0.0166] | -0.0023 [-0.0027, -0.0019] |
| LLᵀ + drift spline g(n) − (b1) three routes | test | -0.0249 [-0.0283, -0.0217] | -0.0168 [-0.0185, -0.0151] |
| LLᵀ reference (no index) − (b1) three routes | test | -0.0229 [-0.0259, -0.0199] | -0.0165 [-0.0183, -0.0148] |
| LLᵀ at 300 cases − (b1) three routes | test | -0.0088 [-0.0117, -0.0060] | -0.0055 [-0.0063, -0.0046] |
| (a) at 300 cases − (b2) three routes + gates | band | +0.0123 [+0.0113, +0.0134] | +0.0028 [+0.0026, +0.0030] |
| (a) single route, 77 layers − (b2) three routes + gates | band | +0.0024 [+0.0021, +0.0028] | +0.0008 [+0.0007, +0.0009] |
| (b1) three routes − (b2) three routes + gates | band | +0.0213 [+0.0201, +0.0225] | +0.0029 [+0.0027, +0.0031] |
| (b1) + data loss on the fine route alone (extra) − (b2) three routes + gates | band | +0.0004 [-0.0002, +0.0010] | +0.0001 [-0.0000, +0.0003] |
| (b2) at 300 cases − (b2) three routes + gates | band | +0.0190 [+0.0177, +0.0205] | +0.0036 [+0.0034, +0.0038] |
| (b2) κ = 0.01 − (b2) three routes + gates | band | -0.0000 [-0.0007, +0.0006] | +0.0007 [+0.0005, +0.0008] |
| (b2) κ = 1 − (b2) three routes + gates | band | +0.0052 [+0.0046, +0.0058] | +0.0024 [+0.0022, +0.0025] |
| (c) splits at 135 m and 255 m (extra) − (b2) three routes + gates | band | +0.0022 [+0.0016, +0.0028] | +0.0015 [+0.0013, +0.0017] |
| (c) shot splitting on (a) − (b2) three routes + gates | band | +0.0123 [+0.0114, +0.0132] | +0.0019 [+0.0018, +0.0021] |
| (d) b2, shared parameters − (b2) three routes + gates | band | +0.0286 [+0.0272, +0.0300] | +0.0160 [+0.0156, +0.0163] |
| (e) b2, no ΔL − (b2) three routes + gates | band | +0.0024 [+0.0020, +0.0029] | +0.0005 [+0.0004, +0.0006] |
| LLᵀ + drift spline g(n) − (b2) three routes + gates | band | +0.0076 [+0.0061, +0.0091] | -0.0072 [-0.0079, -0.0066] |
| LLᵀ reference (no index) − (b2) three routes + gates | band | +0.0075 [+0.0062, +0.0088] | -0.0071 [-0.0077, -0.0065] |
| LLᵀ at 300 cases − (b2) three routes + gates | band | +0.0152 [+0.0140, +0.0165] | +0.0000 [-0.0004, +0.0004] |
| (a) at 300 cases − (b2) three routes + gates | test | +0.0100 [+0.0080, +0.0121] | +0.0024 [+0.0020, +0.0028] |
| (a) single route, 77 layers − (b2) three routes + gates | test | +0.0015 [+0.0008, +0.0023] | +0.0006 [+0.0004, +0.0008] |
| (b1) three routes − (b2) three routes + gates | test | +0.0204 [+0.0179, +0.0232] | +0.0024 [+0.0020, +0.0029] |
| (b1) + data loss on the fine route alone (extra) − (b2) three routes + gates | test | +0.0031 [+0.0015, +0.0044] | +0.0004 [+0.0001, +0.0007] |
| (b2) at 300 cases − (b2) three routes + gates | test | +0.0157 [+0.0135, +0.0182] | +0.0028 [+0.0023, +0.0033] |
| (b2) κ = 0.01 − (b2) three routes + gates | test | +0.0015 [+0.0002, +0.0029] | +0.0008 [+0.0005, +0.0011] |
| (b2) κ = 1 − (b2) three routes + gates | test | +0.0067 [+0.0053, +0.0083] | +0.0022 [+0.0019, +0.0025] |
| (c) splits at 135 m and 255 m (extra) − (b2) three routes + gates | test | +0.0021 [+0.0008, +0.0034] | +0.0017 [+0.0014, +0.0020] |
| (c) shot splitting on (a) − (b2) three routes + gates | test | +0.0118 [+0.0100, +0.0137] | +0.0021 [+0.0019, +0.0024] |
| (d) b2, shared parameters − (b2) three routes + gates | test | +0.0284 [+0.0254, +0.0315] | +0.0147 [+0.0140, +0.0154] |
| (e) b2, no ΔL − (b2) three routes + gates | test | +0.0015 [+0.0006, +0.0024] | +0.0002 [-0.0000, +0.0004] |
| LLᵀ + drift spline g(n) − (b2) three routes + gates | test | -0.0044 [-0.0071, -0.0015] | -0.0143 [-0.0161, -0.0127] |
| LLᵀ reference (no index) − (b2) three routes + gates | test | -0.0024 [-0.0049, +0.0002] | -0.0140 [-0.0158, -0.0124] |
| LLᵀ at 300 cases − (b2) three routes + gates | test | +0.0117 [+0.0092, +0.0142] | -0.0030 [-0.0039, -0.0022] |
| (a) at 300 cases − LLᵀ reference (no index) | band | +0.0048 [+0.0033, +0.0064] | +0.0099 [+0.0093, +0.0106] |
| (a) single route, 77 layers − LLᵀ reference (no index) | band | -0.0051 [-0.0064, -0.0037] | +0.0079 [+0.0073, +0.0085] |
| (b1) three routes − LLᵀ reference (no index) | band | +0.0138 [+0.0123, +0.0154] | +0.0100 [+0.0094, +0.0107] |
| (b1) + data loss on the fine route alone (extra) − LLᵀ reference (no index) | band | -0.0071 [-0.0085, -0.0057] | +0.0072 [+0.0066, +0.0079] |
| (b2) at 300 cases − LLᵀ reference (no index) | band | +0.0115 [+0.0100, +0.0130] | +0.0107 [+0.0100, +0.0114] |
| (b2) three routes + gates − LLᵀ reference (no index) | band | -0.0075 [-0.0088, -0.0062] | +0.0071 [+0.0065, +0.0077] |
| (b2) κ = 0.01 − LLᵀ reference (no index) | band | -0.0075 [-0.0089, -0.0062] | +0.0078 [+0.0072, +0.0084] |
| (b2) κ = 1 − LLᵀ reference (no index) | band | -0.0023 [-0.0037, -0.0010] | +0.0095 [+0.0088, +0.0101] |
| (c) splits at 135 m and 255 m (extra) − LLᵀ reference (no index) | band | -0.0053 [-0.0067, -0.0039] | +0.0086 [+0.0080, +0.0093] |
| (c) shot splitting on (a) − LLᵀ reference (no index) | band | +0.0049 [+0.0034, +0.0062] | +0.0090 [+0.0084, +0.0097] |
| (d) b2, shared parameters − LLᵀ reference (no index) | band | +0.0211 [+0.0195, +0.0228] | +0.0231 [+0.0224, +0.0237] |
| (e) b2, no ΔL − LLᵀ reference (no index) | band | -0.0051 [-0.0064, -0.0037] | +0.0076 [+0.0070, +0.0082] |
| LLᵀ + drift spline g(n) − LLᵀ reference (no index) | band | +0.0001 [-0.0008, +0.0011] | -0.0001 [-0.0005, +0.0002] |
| LLᵀ at 300 cases − LLᵀ reference (no index) | band | +0.0077 [+0.0062, +0.0093] | +0.0071 [+0.0064, +0.0079] |
| (a) at 300 cases − LLᵀ + drift spline g(n) | band | +0.0047 [+0.0031, +0.0064] | +0.0101 [+0.0094, +0.0107] |
| (a) single route, 77 layers − LLᵀ + drift spline g(n) | band | -0.0052 [-0.0067, -0.0036] | +0.0080 [+0.0074, +0.0087] |
| (b1) three routes − LLᵀ + drift spline g(n) | band | +0.0137 [+0.0121, +0.0154] | +0.0102 [+0.0095, +0.0108] |
| (b1) + data loss on the fine route alone (extra) − LLᵀ + drift spline g(n) | band | -0.0072 [-0.0088, -0.0056] | +0.0074 [+0.0067, +0.0080] |
| (b2) at 300 cases − LLᵀ + drift spline g(n) | band | +0.0114 [+0.0097, +0.0132] | +0.0109 [+0.0102, +0.0115] |
| (b2) three routes + gates − LLᵀ + drift spline g(n) | band | -0.0076 [-0.0091, -0.0061] | +0.0072 [+0.0066, +0.0079] |
| (b2) κ = 0.01 − LLᵀ + drift spline g(n) | band | -0.0076 [-0.0090, -0.0062] | +0.0079 [+0.0073, +0.0086] |
| (b2) κ = 1 − LLᵀ + drift spline g(n) | band | -0.0024 [-0.0039, -0.0009] | +0.0096 [+0.0090, +0.0103] |
| (c) splits at 135 m and 255 m (extra) − LLᵀ + drift spline g(n) | band | -0.0054 [-0.0071, -0.0038] | +0.0087 [+0.0081, +0.0094] |
| (c) shot splitting on (a) − LLᵀ + drift spline g(n) | band | +0.0047 [+0.0032, +0.0062] | +0.0092 [+0.0086, +0.0098] |
| (d) b2, shared parameters − LLᵀ + drift spline g(n) | band | +0.0210 [+0.0193, +0.0228] | +0.0232 [+0.0225, +0.0239] |
| (e) b2, no ΔL − LLᵀ + drift spline g(n) | band | -0.0052 [-0.0067, -0.0036] | +0.0077 [+0.0071, +0.0084] |
| LLᵀ reference (no index) − LLᵀ + drift spline g(n) | band | -0.0001 [-0.0011, +0.0008] | +0.0001 [-0.0002, +0.0005] |
| LLᵀ at 300 cases − LLᵀ + drift spline g(n) | band | +0.0076 [+0.0057, +0.0094] | +0.0073 [+0.0066, +0.0080] |
| (a) at 300 cases − LLᵀ + drift spline g(n) | test | +0.0145 [+0.0112, +0.0177] | +0.0167 [+0.0150, +0.0184] |
| (a) single route, 77 layers − LLᵀ + drift spline g(n) | test | +0.0060 [+0.0030, +0.0087] | +0.0149 [+0.0133, +0.0166] |
| (b1) three routes − LLᵀ + drift spline g(n) | test | +0.0249 [+0.0217, +0.0283] | +0.0168 [+0.0151, +0.0185] |
| (b1) + data loss on the fine route alone (extra) − LLᵀ + drift spline g(n) | test | +0.0075 [+0.0046, +0.0103] | +0.0147 [+0.0131, +0.0165] |
| (b2) at 300 cases − LLᵀ + drift spline g(n) | test | +0.0202 [+0.0168, +0.0234] | +0.0171 [+0.0155, +0.0188] |
| (b2) three routes + gates − LLᵀ + drift spline g(n) | test | +0.0044 [+0.0015, +0.0071] | +0.0143 [+0.0127, +0.0161] |
| (b2) κ = 0.01 − LLᵀ + drift spline g(n) | test | +0.0060 [+0.0031, +0.0085] | +0.0151 [+0.0135, +0.0168] |
| (b2) κ = 1 − LLᵀ + drift spline g(n) | test | +0.0112 [+0.0080, +0.0143] | +0.0165 [+0.0149, +0.0183] |
| (c) splits at 135 m and 255 m (extra) − LLᵀ + drift spline g(n) | test | +0.0065 [+0.0037, +0.0093] | +0.0160 [+0.0144, +0.0178] |
| (c) shot splitting on (a) − LLᵀ + drift spline g(n) | test | +0.0162 [+0.0133, +0.0191] | +0.0165 [+0.0149, +0.0182] |
| (d) b2, shared parameters − LLᵀ + drift spline g(n) | test | +0.0328 [+0.0292, +0.0366] | +0.0290 [+0.0273, +0.0308] |
| (e) b2, no ΔL − LLᵀ + drift spline g(n) | test | +0.0059 [+0.0030, +0.0087] | +0.0145 [+0.0130, +0.0162] |
| LLᵀ reference (no index) − LLᵀ + drift spline g(n) | test | +0.0020 [-0.0001, +0.0040] | +0.0003 [-0.0005, +0.0011] |
| LLᵀ at 300 cases − LLᵀ + drift spline g(n) | test | +0.0161 [+0.0124, +0.0196] | +0.0113 [+0.0098, +0.0129] |
| (a) at 300 cases − LLᵀ reference (no index) | test | +0.0125 [+0.0093, +0.0157] | +0.0164 [+0.0146, +0.0181] |
| (a) single route, 77 layers − LLᵀ reference (no index) | test | +0.0040 [+0.0013, +0.0066] | +0.0146 [+0.0128, +0.0163] |
| (b1) three routes − LLᵀ reference (no index) | test | +0.0229 [+0.0199, +0.0259] | +0.0165 [+0.0148, +0.0183] |
| (b1) + data loss on the fine route alone (extra) − LLᵀ reference (no index) | test | +0.0055 [+0.0027, +0.0083] | +0.0144 [+0.0126, +0.0162] |
| (b2) at 300 cases − LLᵀ reference (no index) | test | +0.0182 [+0.0152, +0.0213] | +0.0168 [+0.0151, +0.0185] |
| (b2) three routes + gates − LLᵀ reference (no index) | test | +0.0024 [-0.0002, +0.0049] | +0.0140 [+0.0124, +0.0158] |
| (b2) κ = 0.01 − LLᵀ reference (no index) | test | +0.0040 [+0.0014, +0.0064] | +0.0148 [+0.0131, +0.0165] |
| (b2) κ = 1 − LLᵀ reference (no index) | test | +0.0092 [+0.0064, +0.0121] | +0.0162 [+0.0145, +0.0180] |
| (c) splits at 135 m and 255 m (extra) − LLᵀ reference (no index) | test | +0.0045 [+0.0021, +0.0071] | +0.0158 [+0.0139, +0.0175] |
| (c) shot splitting on (a) − LLᵀ reference (no index) | test | +0.0142 [+0.0116, +0.0169] | +0.0162 [+0.0145, +0.0179] |
| (d) b2, shared parameters − LLᵀ reference (no index) | test | +0.0308 [+0.0277, +0.0341] | +0.0287 [+0.0269, +0.0306] |
| (e) b2, no ΔL − LLᵀ reference (no index) | test | +0.0039 [+0.0014, +0.0065] | +0.0142 [+0.0125, +0.0159] |
| LLᵀ + drift spline g(n) − LLᵀ reference (no index) | test | -0.0020 [-0.0040, +0.0001] | -0.0003 [-0.0011, +0.0005] |
| LLᵀ at 300 cases − LLᵀ reference (no index) | test | +0.0141 [+0.0111, +0.0173] | +0.0110 [+0.0094, +0.0127] |
| (a) at 300 cases − LLᵀ at 300 cases | band | -0.0029 [-0.0043, -0.0015] | +0.0028 [+0.0024, +0.0032] |
| (a) single route, 77 layers − LLᵀ at 300 cases | band | -0.0128 [-0.0141, -0.0115] | +0.0007 [+0.0003, +0.0012] |
| (b1) three routes − LLᵀ at 300 cases | band | +0.0061 [+0.0047, +0.0074] | +0.0029 [+0.0025, +0.0033] |
| (b1) + data loss on the fine route alone (extra) − LLᵀ at 300 cases | band | -0.0148 [-0.0162, -0.0135] | +0.0001 [-0.0003, +0.0005] |
| (b2) at 300 cases − LLᵀ at 300 cases | band | +0.0038 [+0.0025, +0.0052] | +0.0036 [+0.0032, +0.0040] |
| (b2) three routes + gates − LLᵀ at 300 cases | band | -0.0152 [-0.0165, -0.0140] | -0.0000 [-0.0004, +0.0004] |
| (b2) κ = 0.01 − LLᵀ at 300 cases | band | -0.0152 [-0.0165, -0.0139] | +0.0007 [+0.0002, +0.0011] |
| (b2) κ = 1 − LLᵀ at 300 cases | band | -0.0100 [-0.0113, -0.0087] | +0.0024 [+0.0019, +0.0028] |
| (c) splits at 135 m and 255 m (extra) − LLᵀ at 300 cases | band | -0.0130 [-0.0143, -0.0118] | +0.0015 [+0.0011, +0.0019] |
| (c) shot splitting on (a) − LLᵀ at 300 cases | band | -0.0029 [-0.0042, -0.0015] | +0.0019 [+0.0015, +0.0023] |
| (d) b2, shared parameters − LLᵀ at 300 cases | band | +0.0134 [+0.0119, +0.0148] | +0.0159 [+0.0154, +0.0165] |
| (e) b2, no ΔL − LLᵀ at 300 cases | band | -0.0128 [-0.0141, -0.0115] | +0.0005 [+0.0000, +0.0009] |
| LLᵀ + drift spline g(n) − LLᵀ at 300 cases | band | -0.0076 [-0.0094, -0.0057] | -0.0073 [-0.0080, -0.0066] |
| LLᵀ reference (no index) − LLᵀ at 300 cases | band | -0.0077 [-0.0093, -0.0062] | -0.0071 [-0.0079, -0.0064] |
| (a) at 300 cases − LLᵀ at 300 cases | test | -0.0016 [-0.0046, +0.0011] | +0.0054 [+0.0045, +0.0062] |
| (a) single route, 77 layers − LLᵀ at 300 cases | test | -0.0101 [-0.0126, -0.0077] | +0.0036 [+0.0027, +0.0044] |
| (b1) three routes − LLᵀ at 300 cases | test | +0.0088 [+0.0060, +0.0117] | +0.0055 [+0.0046, +0.0063] |
| (b1) + data loss on the fine route alone (extra) − LLᵀ at 300 cases | test | -0.0086 [-0.0113, -0.0061] | +0.0034 [+0.0025, +0.0042] |
| (b2) at 300 cases − LLᵀ at 300 cases | test | +0.0041 [+0.0012, +0.0065] | +0.0058 [+0.0049, +0.0066] |
| (b2) three routes + gates − LLᵀ at 300 cases | test | -0.0117 [-0.0142, -0.0092] | +0.0030 [+0.0022, +0.0039] |
| (b2) κ = 0.01 − LLᵀ at 300 cases | test | -0.0101 [-0.0129, -0.0075] | +0.0038 [+0.0029, +0.0047] |
| (b2) κ = 1 − LLᵀ at 300 cases | test | -0.0049 [-0.0077, -0.0020] | +0.0052 [+0.0043, +0.0061] |
| (c) splits at 135 m and 255 m (extra) − LLᵀ at 300 cases | test | -0.0096 [-0.0121, -0.0070] | +0.0047 [+0.0038, +0.0056] |
| (c) shot splitting on (a) − LLᵀ at 300 cases | test | +0.0001 [-0.0026, +0.0029] | +0.0052 [+0.0042, +0.0060] |
| (d) b2, shared parameters − LLᵀ at 300 cases | test | +0.0167 [+0.0135, +0.0199] | +0.0177 [+0.0166, +0.0188] |
| (e) b2, no ΔL − LLᵀ at 300 cases | test | -0.0102 [-0.0128, -0.0076] | +0.0032 [+0.0023, +0.0041] |
| LLᵀ + drift spline g(n) − LLᵀ at 300 cases | test | -0.0161 [-0.0196, -0.0124] | -0.0113 [-0.0129, -0.0098] |
| LLᵀ reference (no index) − LLᵀ at 300 cases | test | -0.0141 [-0.0173, -0.0111] | -0.0110 [-0.0127, -0.0094] |

## Each route's own output (same trained network, one route through the detector)

| arm | route | test spec | test map | band spec | band map |
|---|---|---|---|---|---|
| (b1) three routes | R1 | 0.0855 | 0.1001 | 0.0861 | 0.0942 |
| (b1) three routes | R2 | 0.1153 | 0.1087 | 0.1179 | 0.1042 |
| (b1) three routes | R3 | 0.1472 | 0.1053 | 0.1490 | 0.1005 |
| (b1) + data loss on the fine route alone (extra) | R1 | 0.0651 | 0.0960 | 0.0620 | 0.0891 |
| (b1) + data loss on the fine route alone (extra) | R2 | 0.1196 | 0.1070 | 0.1207 | 0.1019 |
| (b1) + data loss on the fine route alone (extra) | R3 | 0.1638 | 0.1090 | 0.1650 | 0.1042 |
| (b2) at 300 cases | R1 | 0.0902 | 0.1002 | 0.0932 | 0.0947 |
| (b2) at 300 cases | R2 | 0.1088 | 0.1047 | 0.1118 | 0.1001 |
| (b2) at 300 cases | R3 | 0.1495 | 0.1039 | 0.1510 | 0.0989 |
| (b2) three routes + gates | R1 | 0.0641 | 0.0960 | 0.0645 | 0.0895 |
| (b2) three routes + gates | R2 | 0.1148 | 0.1067 | 0.1159 | 0.1012 |
| (b2) three routes + gates | R3 | 0.1383 | 0.1034 | 0.1392 | 0.0980 |
| (b2) κ = 0.01 | R1 | 0.0653 | 0.0969 | 0.0636 | 0.0901 |
| (b2) κ = 0.01 | R2 | 0.1100 | 0.1095 | 0.1116 | 0.1046 |
| (b2) κ = 0.01 | R3 | 0.1384 | 0.1074 | 0.1376 | 0.1024 |
| (b2) κ = 1 | R1 | 0.0705 | 0.0983 | 0.0686 | 0.0919 |
| (b2) κ = 1 | R2 | 0.1079 | 0.1062 | 0.1085 | 0.1009 |
| (b2) κ = 1 | R3 | 0.1277 | 0.1033 | 0.1277 | 0.0979 |
| (d) b2, shared parameters | R1 | 0.0906 | 0.1107 | 0.0890 | 0.1054 |
| (d) b2, shared parameters | R2 | 0.1628 | 0.1133 | 0.1657 | 0.1091 |
| (d) b2, shared parameters | R3 | 0.1624 | 0.1133 | 0.1653 | 0.1091 |
| (e) b2, no ΔL | R1 | 0.0642 | 0.0962 | 0.0652 | 0.0900 |
| (e) b2, no ΔL | R2 | 0.1174 | 0.1056 | 0.1187 | 0.0998 |
| (e) b2, no ΔL | R3 | 0.1376 | 0.1037 | 0.1374 | 0.0984 |
| (b1) three routes | combined | 0.0816 | 0.0980 | 0.0817 | 0.0919 |
| (b1) + data loss on the fine route alone (extra) | combined | 0.0652 | 0.0960 | 0.0621 | 0.0891 |
| (b2) three routes + gates | combined | 0.0621 | 0.0956 | 0.0617 | 0.0890 |
| (b2) at 300 cases | combined | 0.0777 | 0.0983 | 0.0806 | 0.0926 |
| (b2) κ = 0.01 | combined | 0.0636 | 0.0964 | 0.0617 | 0.0897 |
| (b2) κ = 1 | combined | 0.0688 | 0.0977 | 0.0669 | 0.0914 |
| (d) b2, shared parameters | combined | 0.0905 | 0.1102 | 0.0903 | 0.1049 |
| (e) b2, no ΔL | combined | 0.0636 | 0.0957 | 0.0641 | 0.0895 |

Fine route alone minus the combined output of the same network (positive = the combination is better):

| arm | set | Δ spec RMSE [95%] | Δ map RMSE [95%] |
|---|---|---|---|
| (b1) three routes | band | +0.0041 [+0.0038, +0.0044] | +0.0023 [+0.0022, +0.0024] |
| (b1) three routes | test | +0.0038 [+0.0032, +0.0043] | +0.0021 [+0.0019, +0.0024] |
| (b2) three routes + gates | band | +0.0028 [+0.0024, +0.0032] | +0.0005 [+0.0005, +0.0006] |
| (b2) three routes + gates | test | +0.0020 [+0.0012, +0.0027] | +0.0005 [+0.0004, +0.0006] |

## Learned route weights per frequency region (seed means; each column sums to 1 over routes)

| arm | route | 1556.9 nm | 1558.3 nm | 1559.7 nm | 1561.1 nm | 1562.5 nm | 1563.9 nm | 1565.4 nm | 1566.8 nm |
|---|---|---|---|---|---|---|---|---|---|
| (b1) three routes | R1 | 0.940 | 0.946 | 0.887 | 0.878 | 0.681 | 0.504 | 0.465 | 0.543 |
| (b1) three routes | R2 | 0.029 | 0.027 | 0.058 | 0.065 | 0.203 | 0.299 | 0.327 | 0.361 |
| (b1) three routes | R3 | 0.032 | 0.028 | 0.055 | 0.057 | 0.116 | 0.198 | 0.208 | 0.096 |
| (b2) three routes + gates | R1 | 0.947 | 0.933 | 0.962 | 0.965 | 0.923 | 0.783 | 0.753 | 0.928 |
| (b2) three routes + gates | R2 | 0.028 | 0.035 | 0.020 | 0.020 | 0.047 | 0.144 | 0.190 | 0.056 |
| (b2) three routes + gates | R3 | 0.026 | 0.033 | 0.017 | 0.015 | 0.030 | 0.074 | 0.057 | 0.016 |
| (d) b2, shared parameters | R1 | 0.961 | 0.884 | 0.977 | 0.990 | 0.981 | 0.941 | 0.480 | 0.530 |
| (d) b2, shared parameters | R2 | 0.019 | 0.057 | 0.011 | 0.005 | 0.009 | 0.030 | 0.302 | 0.279 |
| (d) b2, shared parameters | R3 | 0.020 | 0.059 | 0.012 | 0.005 | 0.010 | 0.029 | 0.219 | 0.191 |
| (e) b2, no ΔL | R1 | 0.957 | 0.942 | 0.956 | 0.957 | 0.918 | 0.760 | 0.744 | 0.934 |
| (e) b2, no ΔL | R2 | 0.021 | 0.028 | 0.023 | 0.025 | 0.050 | 0.164 | 0.204 | 0.053 |
| (e) b2, no ΔL | R3 | 0.021 | 0.029 | 0.020 | 0.018 | 0.031 | 0.076 | 0.052 | 0.013 |
| (b2) at 300 cases | R1 | 0.943 | 0.926 | 0.825 | 0.830 | 0.787 | 0.723 | 0.726 | 0.884 |
| (b2) at 300 cases | R2 | 0.030 | 0.044 | 0.103 | 0.105 | 0.152 | 0.221 | 0.248 | 0.111 |
| (b2) at 300 cases | R3 | 0.026 | 0.030 | 0.072 | 0.065 | 0.061 | 0.056 | 0.027 | 0.005 |
| (b2) κ = 0.01 | R1 | 0.955 | 0.937 | 0.933 | 0.940 | 0.915 | 0.818 | 0.712 | 0.900 |
| (b2) κ = 0.01 | R2 | 0.025 | 0.035 | 0.044 | 0.038 | 0.052 | 0.087 | 0.143 | 0.057 |
| (b2) κ = 0.01 | R3 | 0.020 | 0.027 | 0.023 | 0.022 | 0.033 | 0.095 | 0.145 | 0.043 |
| (b2) κ = 1 | R1 | 0.940 | 0.916 | 0.901 | 0.943 | 0.903 | 0.683 | 0.819 | 0.944 |
| (b2) κ = 1 | R2 | 0.030 | 0.043 | 0.052 | 0.032 | 0.054 | 0.224 | 0.152 | 0.046 |
| (b2) κ = 1 | R3 | 0.031 | 0.041 | 0.047 | 0.025 | 0.042 | 0.093 | 0.029 | 0.010 |
| (b1) + data loss on the fine route alone (extra) | R1 | 0.996 | 0.997 | 0.995 | 0.997 | 0.996 | 0.980 | 0.969 | 0.994 |
| (b1) + data loss on the fine route alone (extra) | R2 | 0.002 | 0.001 | 0.002 | 0.001 | 0.002 | 0.011 | 0.018 | 0.004 |
| (b1) + data loss on the fine route alone (extra) | R3 | 0.002 | 0.002 | 0.002 | 0.001 | 0.002 | 0.009 | 0.012 | 0.002 |

## Gates, effective Lagrangians and consistency (seed means)

| arm | gate mean R1 / R2 / R3 | gate max | δ (Kerr term) R1 / R2 / R3 | c(ω) rms R1 / R2 / R3 (rad/km) | consistency R1–R3, R2–R3 (mean over z) | DEL residual R1 / R2 / R3 (effective) | DEL residual (plain midpoint) |
|---|---|---|---|---|---|---|---|
| (b1) three routes | off | — | +0.0544 / -0.0060 / +0.1236 | 1.71 / 1.99 / 3.73 | 1.068, 0.355 | 0.071 / 0.006 / 0.034 | 0.078 / 0.030 / 0.068 |
| (b2) three routes + gates | 0.004 / 0.005 / 0.395 | 0.500 | +0.0247 / -0.0038 / +0.1254 | 2.03 / 3.48 / 4.23 | 0.494, 0.461 | 0.054 / 0.002 / 0.080 | 0.060 / 0.099 / 0.118 |
| (d) b2, shared parameters | 0.007 / 0.144 / 0.120 | 0.412 | +0.1575 / +0.1170 / -0.2050 | 12.10 / 14.34 / 18.24 | 1.353, 1.232 | 0.363 / 0.329 / 0.489 | 0.440 / 0.438 / 0.643 |
| (e) b2, no ΔL | 0.003 / 0.011 / 0.373 | 0.500 | +0.0000 / +0.0000 / +0.0000 | 0.00 / 0.00 / 0.00 | 0.545, 0.534 | 0.057 / 0.002 / 0.095 | 0.057 / 0.002 / 0.095 |
| (b2) at 300 cases | 0.008 / 0.009 / 0.322 | 0.500 | +0.0016 / -0.0082 / +0.1891 | 0.97 / 2.10 / 2.71 | 0.521, 0.409 | 0.051 / 0.005 / 0.064 | 0.053 / 0.025 / 0.115 |
| (b2) κ = 0.01 | 0.002 / 0.011 / 0.085 | 0.484 | +0.0211 / +0.0009 / +0.0961 | 1.94 / 2.54 / 1.47 | 0.494, 1.140 | 0.058 / 0.001 / 0.024 | 0.063 / 0.043 / 0.042 |
| (b2) κ = 1 | 0.008 / 0.007 / 0.452 | 0.500 | +0.0138 / -0.0078 / +0.0717 | 2.12 / 2.31 / 3.87 | 0.403, 0.342 | 0.038 / 0.003 / 0.081 | 0.046 / 0.048 / 0.103 |
| (b1) + data loss on the fine route alone (extra) | off | — | +0.0296 / -0.0010 / +0.0730 | 3.00 / 2.58 / 6.81 | 1.348, 0.391 | 0.099 / 0.001 / 0.057 | 0.111 / 0.044 / 0.111 |

## Shot splitting

| arm | split boundaries (layer, z) | learned kick level (dB rel. field), per seed |
|---|---|---|
| (c) shot splitting on (a) | 1 (5 m), 73 (365 m) | (-29.1, -35.5); (-15.2, -37.4); (-16.2, -40.0) |
| (c) splits at 135 m and 255 m (extra) | 27 (135 m), 51 (255 m) | (-16.0, -21.4) |

## DEL residual of the single-route arms (relative, MI band, 10 val cases)

| arm | DEL residual |
|---|---|
| (a) single route, 77 layers | 0.0521 ± 0.0047 |
| (c) shot splitting on (a) | 0.0480 ± 0.0026 |
| (a) at 300 cases | 0.0648 ± 0.0033 |
| (c) splits at 135 m and 255 m (extra) | 0.0455 |
