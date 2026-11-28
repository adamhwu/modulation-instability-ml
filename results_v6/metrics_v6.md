# v6 metrics

Spectrum / map RMSE in the paper's units. Skill against the 2,989-case train mean. "±" = spread across seeds; [..] = bootstrap 95% interval over cases of the seed-averaged error (does not include seed-to-seed variation).

## Selection set: 70 non-band val cases

| model | seeds | spectrum | map | map skill | best step |
|---|---|---|---|---|---|
| (a) single route (v5) | 3 | 0.0646 ± 0.0025 | 0.1037 ± 0.0008 | -0.048 ± +0.017 | 3000, 2900, 3000 |
| (b2) three routes + gates (v5) | 3 | 0.0630 ± 0.0026 | 0.1031 ± 0.0008 | -0.037 ± +0.016 | 2900, 2900, 3000 |
| LLᵀ reference (v5) | 3 | 0.0562 ± 0.0013 | 0.0861 ± 0.0004 | +0.277 ± +0.006 | 750, 750, 1000 |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | 3 | 0.0557 ± 0.0009 | 0.0901 ± 0.0011 | +0.209 ± +0.020 | 250, 500, 250 |
| bridge on b2: LLᵀ map (seeds + physics features) | 3 | 0.0553 ± 0.0011 | 0.0900 ± 0.0009 | +0.210 ± +0.016 | 1250, 2000, 250 |
| bridge on b2: LLᵀ map from 8 physics components only | 3 | 0.0603 ± 0.0041 | 0.0955 ± 0.0022 | +0.110 ± +0.042 | 250, 250, 250 |
| bridge on b2: LLᵀ map from physics features only | 3 | 0.0583 ± 0.0033 | 0.0917 ± 0.0017 | +0.179 ± +0.031 | 250, 500, 250 |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | 3 | 0.0560 ± 0.0016 | 0.0872 ± 0.0005 | +0.258 ± +0.008 | 750, 750, 250 |
| bridge on b2: each route's map + LLᵀ (seeds) | 3 | 0.0562 ± 0.0016 | 0.0869 ± 0.0006 | +0.262 ± +0.011 | 750, 750, 250 |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | 3 | 0.0577 ± 0.0025 | 0.0909 ± 0.0005 | +0.194 ± +0.009 | 500, 500, 6750 |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | 3 | 0.0555 ± 0.0005 | 0.0897 ± 0.0005 | +0.216 ± +0.008 | 250, 500, 250 |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | 3 | 0.0546 ± 0.0028 | 0.0898 ± 0.0013 | +0.212 ± +0.023 | 3000, 1500, 2500 |
| bridge on b2: physics map + LLᵀ (physics features only) | 3 | 0.0570 ± 0.0034 | 0.0914 ± 0.0012 | +0.186 ± +0.021 | 3000, 750, 250 |
| bridge on J2: physics map + LLᵀ (seeds) | 2 | 0.0562 ± 0.0008 | 0.0860 ± 0.0006 | +0.278 ± +0.011 | 750, 750 |
| bridge on J: physics map + LLᵀ (seeds) | 1 | 0.0556 | 0.0854 | +0.289 | 750 |
| bridge on PR: physics map + LLᵀ (seeds) | 3 | 0.0578 ± 0.0020 | 0.0872 ± 0.0004 | +0.258 ± +0.007 | 750, 750, 250 |
| bridge on P: physics map + LLᵀ (seeds) | 3 | 0.0556 ± 0.0009 | 0.0866 ± 0.0004 | +0.269 ± +0.007 | 750, 750, 750 |
| bridge on S: physics map + LLᵀ (seeds) | 2 | 0.0568 ± 0.0002 | 0.0869 ± 0.0008 | +0.264 ± +0.014 | 750, 750 |
| bridge on a: physics map + LLᵀ (seeds) | 3 | 0.0552 ± 0.0008 | 0.0864 ± 0.0008 | +0.272 ± +0.013 | 750, 750, 250 |
| bridge on b2: physics map + LLᵀ (seeds) | 3 | 0.0558 ± 0.0010 | 0.0870 ± 0.0003 | +0.262 ± +0.005 | 750, 750, 250 |
| joint, with the physics also fitting the data alone | 2 | 0.0576 ± 0.0008 | 0.0885 ± 0.0004 | +0.236 ± +0.007 | 3000, 2900 |
| joint (physics also fits alone), physics part alone | 2 | 0.0767 ± 0.0075 | 0.1052 ± 0.0002 | -0.080 ± +0.005 | — |
| joint (b2) + LLᵀ head, end to end | 1 | 0.0577 | 0.0882 | +0.240 | 3000 |
| joint run, physics part alone | 1 | 0.1203 | 0.1114 | -0.210 | — |
| parareal: coarse predicts, fine fills in (gated) | 3 | 0.0689 ± 0.0043 | 0.1037 ± 0.0006 | -0.050 ± +0.012 | 2900, 2900, 2900 |
| pooled shots (b2 routes) | 3 | 0.0595 ± 0.0008 | 0.1019 ± 0.0007 | -0.013 ± +0.015 | 3000, 2800, 3000 |
| single network, three ways through | 2 | 0.0673 ± 0.0029 | 0.1042 ± 0.0012 | -0.060 ± +0.025 | 3000, 2900 |
| shared first 96 m | 1 | 0.0682 | 0.1040 | -0.056 | 3000 |

## Weight of the physics correlation matrix in the 'sum' bridges (mean a over pixels and val cases; start 0.5)

| bridge | a |
|---|---|
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | 0.370 ± 0.114 |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | 0.490 ± 0.030 |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | 0.390 ± 0.018 |
| bridge on b2: physics map + LLᵀ (physics features only) | 0.445 ± 0.078 |
| bridge on J2: physics map + LLᵀ (seeds) | 0.473 ± 0.005 |
| bridge on J: physics map + LLᵀ (seeds) | 0.518 |
| bridge on PR: physics map + LLᵀ (seeds) | 0.491 ± 0.024 |
| bridge on P: physics map + LLᵀ (seeds) | 0.554 ± 0.015 |
| bridge on S: physics map + LLᵀ (seeds) | 0.470 ± 0.013 |
| bridge on a: physics map + LLᵀ (seeds) | 0.493 ± 0.036 |
| bridge on b2: physics map + LLᵀ (seeds) | 0.500 ± 0.036 |

## Training behaviour of the v6 physics arms

| arm | seeds | grad median | steps > 1e3 | chaos | s / step | GB | min |
|---|---|---|---|---|---|---|---|
| joint, with the physics also fitting the data alone | 2 | 10.5 ± 2.6 | 2.80% | 2.40 ± 0.32 | 0.44 | 11.7 | 24 |
| joint (b2) + LLᵀ head, end to end | 1 | 1.8 | 0.00% | 1.94 | 0.46 | 11.7 | 25 |
| parareal: coarse predicts, fine fills in (gated) | 3 | 9.0 ± 1.0 | 0.03% | 3.66 ± 0.53 | 0.48 | 8.2 | 27 |
| pooled shots (b2 routes) | 3 | 6.0 ± 0.3 | 0.00% | 2.85 ± 0.08 | 0.42 | 11.4 | 23 |
| single network, three ways through | 2 | 4.6 ± 1.0 | 2.53% | 2.94 ± 0.25 | 0.45 | 12.8 | 25 |
| shared first 96 m | 1 | 5.4 | 0.33% | 2.72 | 0.33 | 11.3 | 18 |

## Standard test set (200 cases)

| model | seeds | spectrum | map | map skill | valid |
|---|---|---|---|---|---|
| LLᵀ reference (v5) | 3 | 0.0597 ± 0.0005 [0.0570, 0.0623] | 0.0815 ± 0.0008 [0.0787, 0.0842] | +0.248 | 1.00 |
| (a) single route (v5) | 3 | 0.0636 ± 0.0017 [0.0608, 0.0665] | 0.0961 ± 0.0005 [0.0932, 0.0987] | -0.046 | 1.00 |
| (b2) three routes + gates (v5) | 3 | 0.0621 ± 0.0026 [0.0592, 0.0648] | 0.0956 ± 0.0007 [0.0926, 0.0982] | -0.034 | 1.00 |
| H0: (b2) spectrum + LLᵀ map, no training | 3 | 0.0621 ± 0.0026 [0.0592, 0.0648] | 0.0815 ± 0.0008 [0.0787, 0.0842] | +0.248 | 1.00 |
| H0: (a) spectrum + LLᵀ map, no training | 3 | 0.0636 ± 0.0017 [0.0608, 0.0665] | 0.0815 ± 0.0008 [0.0787, 0.0842] | +0.248 | 1.00 |
| H0: pooled-shots spectrum + LLᵀ map | 3 | 0.0598 ± 0.0006 [0.0573, 0.0626] | 0.0815 ± 0.0008 [0.0787, 0.0842] | +0.248 | 1.00 |
| H0: parareal spectrum + LLᵀ map | 3 | 0.0686 ± 0.0035 [0.0659, 0.0714] | 0.0815 ± 0.0008 [0.0787, 0.0842] | +0.248 | 1.00 |
| H0: J2 physics spectrum + LLᵀ map | 2 | 0.0764 ± 0.0121 [0.0743, 0.0796] | 0.0820 ± 0.0002 [0.0792, 0.0846] | +0.239 | 1.00 |
| H0: single-network spectrum + LLᵀ map | 2 | 0.0654 ± 0.0011 [0.0623, 0.0684] | 0.0820 ± 0.0002 [0.0792, 0.0846] | +0.239 | 1.00 |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | 3 | 0.0586 ± 0.0014 [0.0561, 0.0612] | 0.0859 ± 0.0009 [0.0830, 0.0885] | +0.164 | 1.00 |
| bridge on b2: LLᵀ map (seeds + physics features) | 3 | 0.0589 ± 0.0019 [0.0564, 0.0614] | 0.0881 ± 0.0027 [0.0852, 0.0907] | +0.121 | 1.00 |
| bridge on b2: LLᵀ map from 8 physics components only | 3 | 0.0608 ± 0.0019 [0.0582, 0.0633] | 0.0882 ± 0.0012 [0.0851, 0.0910] | +0.120 | 1.00 |
| bridge on b2: LLᵀ map from physics features only | 3 | 0.0607 ± 0.0031 [0.0584, 0.0631] | 0.0879 ± 0.0011 [0.0850, 0.0906] | +0.125 | 1.00 |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | 3 | 0.0565 ± 0.0006 [0.0542, 0.0592] | 0.0828 ± 0.0012 [0.0800, 0.0854] | +0.225 | 1.00 |
| bridge on b2: each route's map + LLᵀ (seeds) | 3 | 0.0569 ± 0.0006 [0.0545, 0.0595] | 0.0830 ± 0.0014 [0.0802, 0.0857] | +0.220 | 1.00 |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | 3 | 0.0594 ± 0.0019 [0.0571, 0.0621] | 0.0865 ± 0.0024 [0.0836, 0.0892] | +0.152 | 1.00 |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | 3 | 0.0586 ± 0.0014 [0.0562, 0.0613] | 0.0858 ± 0.0009 [0.0829, 0.0884] | +0.166 | 1.00 |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | 3 | 0.0589 ± 0.0019 [0.0565, 0.0613] | 0.0892 ± 0.0017 [0.0864, 0.0917] | +0.099 | 1.00 |
| bridge on b2: physics map + LLᵀ (physics features only) | 3 | 0.0597 ± 0.0020 [0.0573, 0.0619] | 0.0898 ± 0.0033 [0.0869, 0.0925] | +0.086 | 1.00 |
| bridge on J: physics map + LLᵀ (seeds) | 1 | 0.0591 [0.0564, 0.0621] | 0.0821 [0.0792, 0.0848] | +0.237 | 1.00 |
| bridge on J2: physics map + LLᵀ (seeds) | 2 | 0.0572 ± 0.0013 [0.0547, 0.0600] | 0.0817 ± 0.0004 [0.0790, 0.0843] | +0.244 | 1.00 |
| bridge on P: physics map + LLᵀ (seeds) | 3 | 0.0563 ± 0.0004 [0.0539, 0.0591] | 0.0816 ± 0.0003 [0.0788, 0.0843] | +0.246 | 1.00 |
| bridge on PR: physics map + LLᵀ (seeds) | 3 | 0.0594 ± 0.0011 [0.0569, 0.0619] | 0.0826 ± 0.0016 [0.0799, 0.0852] | +0.228 | 1.00 |
| bridge on S: physics map + LLᵀ (seeds) | 2 | 0.0571 ± 0.0002 [0.0544, 0.0601] | 0.0819 ± 0.0000 [0.0790, 0.0846] | +0.241 | 1.00 |
| bridge on a: physics map + LLᵀ (seeds) | 3 | 0.0572 ± 0.0010 [0.0548, 0.0598] | 0.0827 ± 0.0022 [0.0800, 0.0854] | +0.225 | 1.00 |
| bridge on b2: physics map + LLᵀ (seeds) | 3 | 0.0568 ± 0.0006 [0.0544, 0.0595] | 0.0830 ± 0.0015 [0.0802, 0.0856] | +0.221 | 1.00 |
| parareal: coarse predicts, fine fills in (gated) | 3 | 0.0686 ± 0.0035 [0.0659, 0.0714] | 0.0965 ± 0.0006 [0.0937, 0.0991] | -0.055 | 1.00 |
| pooled shots (b2 routes) | 3 | 0.0598 ± 0.0006 [0.0573, 0.0626] | 0.0946 ± 0.0006 [0.0917, 0.0972] | -0.013 | 1.00 |
| single network, three ways through | 2 | 0.0654 ± 0.0011 [0.0623, 0.0684] | 0.0969 ± 0.0009 [0.0940, 0.0994] | -0.063 | 1.00 |
| shared first 96 m | 1 | 0.0653 [0.0622, 0.0683] | 0.0968 [0.0939, 0.0994] | -0.062 | 1.00 |
| joint (b2) + LLᵀ head, end to end | 1 | 0.0607 [0.0573, 0.0642] | 0.0843 [0.0815, 0.0869] | +0.196 | 1.00 |
| joint run, physics part alone | 1 | 0.1302 [0.1268, 0.1340] | 0.1054 [0.1029, 0.1077] | -0.258 | 1.00 |
| joint, with the physics also fitting the data alone | 2 | 0.0595 ± 0.0022 [0.0568, 0.0622] | 0.0841 ± 0.0001 [0.0813, 0.0867] | +0.199 | 1.00 |
| joint (physics also fits alone), physics part alone | 2 | 0.0764 ± 0.0121 [0.0743, 0.0796] | 0.0982 ± 0.0002 [0.0955, 0.1007] | -0.092 | 1.00 |

## Band set (1000 cases, never trained on)

| model | seeds | spectrum | map | map skill | valid |
|---|---|---|---|---|---|
| LLᵀ reference (v5) | 3 | 0.0692 ± 0.0011 [0.0678, 0.0707] | 0.0819 ± 0.0011 [0.0808, 0.0830] | +0.134 | 1.00 |
| (a) single route (v5) | 3 | 0.0640 ± 0.0033 [0.0629, 0.0654] | 0.0898 ± 0.0006 [0.0886, 0.0908] | -0.041 | 1.00 |
| (b2) three routes + gates (v5) | 3 | 0.0617 ± 0.0011 [0.0606, 0.0630] | 0.0890 ± 0.0007 [0.0879, 0.0900] | -0.023 | 1.00 |
| H0: (b2) spectrum + LLᵀ map, no training | 3 | 0.0617 ± 0.0011 [0.0606, 0.0630] | 0.0819 ± 0.0011 [0.0808, 0.0830] | +0.134 | 1.00 |
| H0: (a) spectrum + LLᵀ map, no training | 3 | 0.0640 ± 0.0033 [0.0629, 0.0654] | 0.0819 ± 0.0011 [0.0808, 0.0830] | +0.134 | 1.00 |
| H0: pooled-shots spectrum + LLᵀ map | 3 | 0.0608 ± 0.0014 [0.0595, 0.0622] | 0.0819 ± 0.0011 [0.0808, 0.0830] | +0.134 | 1.00 |
| H0: parareal spectrum + LLᵀ map | 3 | 0.0687 ± 0.0025 [0.0675, 0.0701] | 0.0819 ± 0.0011 [0.0808, 0.0830] | +0.134 | 1.00 |
| H0: J2 physics spectrum + LLᵀ map | 2 | 0.0754 ± 0.0131 [0.0747, 0.0773] | 0.0818 ± 0.0016 [0.0807, 0.0830] | +0.135 | 1.00 |
| H0: single-network spectrum + LLᵀ map | 2 | 0.0647 ± 0.0007 [0.0635, 0.0661] | 0.0818 ± 0.0016 [0.0807, 0.0830] | +0.135 | 1.00 |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | 3 | 0.0624 ± 0.0005 [0.0613, 0.0636] | 0.0828 ± 0.0014 [0.0817, 0.0840] | +0.114 | 1.00 |
| bridge on b2: LLᵀ map (seeds + physics features) | 3 | 0.0615 ± 0.0010 [0.0604, 0.0626] | 0.0845 ± 0.0027 [0.0834, 0.0857] | +0.078 | 1.00 |
| bridge on b2: LLᵀ map from 8 physics components only | 3 | 0.0617 ± 0.0002 [0.0605, 0.0629] | 0.0818 ± 0.0002 [0.0806, 0.0830] | +0.136 | 1.00 |
| bridge on b2: LLᵀ map from physics features only | 3 | 0.0635 ± 0.0005 [0.0624, 0.0648] | 0.0832 ± 0.0011 [0.0822, 0.0843] | +0.105 | 1.00 |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | 3 | 0.0633 ± 0.0004 [0.0622, 0.0646] | 0.0821 ± 0.0009 [0.0810, 0.0832] | +0.129 | 1.00 |
| bridge on b2: each route's map + LLᵀ (seeds) | 3 | 0.0640 ± 0.0011 [0.0628, 0.0653] | 0.0824 ± 0.0008 [0.0814, 0.0835] | +0.123 | 1.00 |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | 3 | 0.0662 ± 0.0029 [0.0651, 0.0675] | 0.0857 ± 0.0027 [0.0845, 0.0869] | +0.052 | 1.00 |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | 3 | 0.0632 ± 0.0014 [0.0622, 0.0644] | 0.0828 ± 0.0012 [0.0816, 0.0839] | +0.115 | 1.00 |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | 3 | 0.0616 ± 0.0006 [0.0604, 0.0629] | 0.0855 ± 0.0007 [0.0844, 0.0867] | +0.055 | 1.00 |
| bridge on b2: physics map + LLᵀ (physics features only) | 3 | 0.0635 ± 0.0002 [0.0624, 0.0648] | 0.0861 ± 0.0031 [0.0850, 0.0872] | +0.043 | 1.00 |
| bridge on J: physics map + LLᵀ (seeds) | 1 | 0.0691 [0.0675, 0.0708] | 0.0821 [0.0810, 0.0833] | +0.129 | 1.00 |
| bridge on J2: physics map + LLᵀ (seeds) | 2 | 0.0663 ± 0.0025 [0.0649, 0.0678] | 0.0819 ± 0.0015 [0.0808, 0.0831] | +0.133 | 1.00 |
| bridge on P: physics map + LLᵀ (seeds) | 3 | 0.0626 ± 0.0014 [0.0614, 0.0639] | 0.0816 ± 0.0004 [0.0805, 0.0827] | +0.140 | 1.00 |
| bridge on PR: physics map + LLᵀ (seeds) | 3 | 0.0679 ± 0.0005 [0.0666, 0.0693] | 0.0815 ± 0.0002 [0.0805, 0.0826] | +0.142 | 1.00 |
| bridge on S: physics map + LLᵀ (seeds) | 2 | 0.0667 ± 0.0012 [0.0654, 0.0680] | 0.0822 ± 0.0013 [0.0811, 0.0834] | +0.127 | 1.00 |
| bridge on a: physics map + LLᵀ (seeds) | 3 | 0.0645 ± 0.0021 [0.0634, 0.0658] | 0.0824 ± 0.0007 [0.0813, 0.0834] | +0.124 | 1.00 |
| bridge on b2: physics map + LLᵀ (seeds) | 3 | 0.0639 ± 0.0001 [0.0627, 0.0652] | 0.0823 ± 0.0010 [0.0813, 0.0834] | +0.125 | 1.00 |
| parareal: coarse predicts, fine fills in (gated) | 3 | 0.0687 ± 0.0025 [0.0675, 0.0701] | 0.0905 ± 0.0008 [0.0894, 0.0915] | -0.057 | 1.00 |
| pooled shots (b2 routes) | 3 | 0.0608 ± 0.0014 [0.0595, 0.0622] | 0.0881 ± 0.0003 [0.0870, 0.0891] | -0.002 | 1.00 |
| single network, three ways through | 2 | 0.0647 ± 0.0007 [0.0635, 0.0661] | 0.0905 ± 0.0012 [0.0894, 0.0916] | -0.058 | 1.00 |
| shared first 96 m | 1 | 0.0636 [0.0624, 0.0649] | 0.0902 [0.0891, 0.0913] | -0.051 | 1.00 |
| joint (b2) + LLᵀ head, end to end | 1 | 0.0687 [0.0673, 0.0702] | 0.0812 [0.0800, 0.0823] | +0.149 | 1.00 |
| joint run, physics part alone | 1 | 0.1342 [0.1324, 0.1359] | 0.1004 [0.0994, 0.1014] | -0.302 | 1.00 |
| joint, with the physics also fitting the data alone | 2 | 0.0665 ± 0.0029 [0.0653, 0.0679] | 0.0803 ± 0.0005 [0.0792, 0.0813] | +0.168 | 1.00 |
| joint (physics also fits alone), physics part alone | 2 | 0.0754 ± 0.0131 [0.0747, 0.0773] | 0.0921 ± 0.0005 [0.0910, 0.0931] | -0.095 | 1.00 |

## Paired differences against the v5 LLᵀ reference and H0 (negative = better)

| model | vs | set | Δ spectrum [95%] | Δ map [95%] |
|---|---|---|---|---|
| LLᵀ reference (v5) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0024 [-0.0049, +0.0002] | +0.0000 [+0.0000, +0.0000] |
| LLᵀ reference (v5) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0075 [+0.0062, +0.0088] | +0.0000 [+0.0000, +0.0000] |
| LLᵀ reference (v5) | (b2) three routes + gates (v5) | test | -0.0024 [-0.0049, +0.0002] | -0.0140 [-0.0158, -0.0124] |
| LLᵀ reference (v5) | (b2) three routes + gates (v5) | band | +0.0075 [+0.0062, +0.0088] | -0.0071 [-0.0077, -0.0065] |
| (a) single route (v5) | LLᵀ reference (v5) | test | +0.0040 [+0.0013, +0.0066] | +0.0146 [+0.0128, +0.0163] |
| (a) single route (v5) | LLᵀ reference (v5) | band | -0.0051 [-0.0064, -0.0037] | +0.0079 [+0.0073, +0.0085] |
| (a) single route (v5) | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0015 [+0.0008, +0.0023] | +0.0146 [+0.0128, +0.0163] |
| (a) single route (v5) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0024 [+0.0021, +0.0028] | +0.0079 [+0.0073, +0.0085] |
| (a) single route (v5) | (b2) three routes + gates (v5) | test | +0.0015 [+0.0008, +0.0023] | +0.0006 [+0.0004, +0.0008] |
| (a) single route (v5) | (b2) three routes + gates (v5) | band | +0.0024 [+0.0021, +0.0028] | +0.0008 [+0.0007, +0.0009] |
| (b2) three routes + gates (v5) | LLᵀ reference (v5) | test | +0.0024 [-0.0002, +0.0049] | +0.0140 [+0.0124, +0.0158] |
| (b2) three routes + gates (v5) | LLᵀ reference (v5) | band | -0.0075 [-0.0088, -0.0062] | +0.0071 [+0.0065, +0.0077] |
| (b2) three routes + gates (v5) | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0000 [+0.0000, +0.0000] | +0.0140 [+0.0124, +0.0158] |
| (b2) three routes + gates (v5) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0000 [+0.0000, +0.0000] | +0.0071 [+0.0065, +0.0077] |
| H0: (b2) spectrum + LLᵀ map, no training | LLᵀ reference (v5) | test | +0.0024 [-0.0002, +0.0049] | +0.0000 [+0.0000, +0.0000] |
| H0: (b2) spectrum + LLᵀ map, no training | LLᵀ reference (v5) | band | -0.0075 [-0.0088, -0.0062] | +0.0000 [+0.0000, +0.0000] |
| H0: (b2) spectrum + LLᵀ map, no training | (b2) three routes + gates (v5) | test | +0.0000 [+0.0000, +0.0000] | -0.0140 [-0.0158, -0.0124] |
| H0: (b2) spectrum + LLᵀ map, no training | (b2) three routes + gates (v5) | band | +0.0000 [+0.0000, +0.0000] | -0.0071 [-0.0077, -0.0065] |
| H0: (a) spectrum + LLᵀ map, no training | LLᵀ reference (v5) | test | +0.0040 [+0.0013, +0.0066] | +0.0000 [+0.0000, +0.0000] |
| H0: (a) spectrum + LLᵀ map, no training | LLᵀ reference (v5) | band | -0.0051 [-0.0064, -0.0037] | +0.0000 [+0.0000, +0.0000] |
| H0: (a) spectrum + LLᵀ map, no training | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0015 [+0.0008, +0.0023] | +0.0000 [+0.0000, +0.0000] |
| H0: (a) spectrum + LLᵀ map, no training | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0024 [+0.0021, +0.0028] | +0.0000 [+0.0000, +0.0000] |
| H0: (a) spectrum + LLᵀ map, no training | (b2) three routes + gates (v5) | test | +0.0015 [+0.0008, +0.0023] | -0.0140 [-0.0158, -0.0124] |
| H0: (a) spectrum + LLᵀ map, no training | (b2) three routes + gates (v5) | band | +0.0024 [+0.0021, +0.0028] | -0.0071 [-0.0077, -0.0065] |
| H0: pooled-shots spectrum + LLᵀ map | LLᵀ reference (v5) | test | +0.0002 [-0.0021, +0.0024] | +0.0000 [+0.0000, +0.0000] |
| H0: pooled-shots spectrum + LLᵀ map | LLᵀ reference (v5) | band | -0.0084 [-0.0097, -0.0072] | +0.0000 [+0.0000, +0.0000] |
| H0: pooled-shots spectrum + LLᵀ map | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0023 [-0.0037, -0.0008] | +0.0000 [+0.0000, +0.0000] |
| H0: pooled-shots spectrum + LLᵀ map | H0: (b2) spectrum + LLᵀ map, no training | band | -0.0009 [-0.0014, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| H0: pooled-shots spectrum + LLᵀ map | (b2) three routes + gates (v5) | test | -0.0023 [-0.0037, -0.0008] | -0.0140 [-0.0158, -0.0124] |
| H0: pooled-shots spectrum + LLᵀ map | (b2) three routes + gates (v5) | band | -0.0009 [-0.0014, -0.0004] | -0.0071 [-0.0077, -0.0065] |
| H0: parareal spectrum + LLᵀ map | LLᵀ reference (v5) | test | +0.0090 [+0.0065, +0.0117] | +0.0000 [+0.0000, +0.0000] |
| H0: parareal spectrum + LLᵀ map | LLᵀ reference (v5) | band | -0.0004 [-0.0018, +0.0009] | +0.0000 [+0.0000, +0.0000] |
| H0: parareal spectrum + LLᵀ map | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0066 [+0.0053, +0.0080] | +0.0000 [+0.0000, +0.0000] |
| H0: parareal spectrum + LLᵀ map | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0071 [+0.0062, +0.0079] | +0.0000 [+0.0000, +0.0000] |
| H0: parareal spectrum + LLᵀ map | (b2) three routes + gates (v5) | test | +0.0066 [+0.0053, +0.0080] | -0.0140 [-0.0158, -0.0124] |
| H0: parareal spectrum + LLᵀ map | (b2) three routes + gates (v5) | band | +0.0071 [+0.0062, +0.0079] | -0.0071 [-0.0077, -0.0065] |
| H0: J2 physics spectrum + LLᵀ map | LLᵀ reference (v5) | test | +0.0172 [+0.0144, +0.0202] | +0.0005 [+0.0001, +0.0008] |
| H0: J2 physics spectrum + LLᵀ map | LLᵀ reference (v5) | band | +0.0068 [+0.0053, +0.0083] | -0.0001 [-0.0002, +0.0001] |
| H0: J2 physics spectrum + LLᵀ map | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0148 [+0.0129, +0.0167] | +0.0005 [+0.0001, +0.0008] |
| H0: J2 physics spectrum + LLᵀ map | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0143 [+0.0132, +0.0153] | -0.0001 [-0.0002, +0.0001] |
| H0: J2 physics spectrum + LLᵀ map | (b2) three routes + gates (v5) | test | +0.0148 [+0.0129, +0.0167] | -0.0136 [-0.0153, -0.0119] |
| H0: J2 physics spectrum + LLᵀ map | (b2) three routes + gates (v5) | band | +0.0143 [+0.0132, +0.0153] | -0.0072 [-0.0078, -0.0066] |
| H0: single-network spectrum + LLᵀ map | LLᵀ reference (v5) | test | +0.0058 [+0.0030, +0.0085] | +0.0005 [+0.0001, +0.0008] |
| H0: single-network spectrum + LLᵀ map | LLᵀ reference (v5) | band | -0.0045 [-0.0059, -0.0031] | -0.0001 [-0.0002, +0.0001] |
| H0: single-network spectrum + LLᵀ map | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0033 [+0.0025, +0.0042] | +0.0005 [+0.0001, +0.0008] |
| H0: single-network spectrum + LLᵀ map | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0030 [+0.0026, +0.0034] | -0.0001 [-0.0002, +0.0001] |
| H0: single-network spectrum + LLᵀ map | (b2) three routes + gates (v5) | test | +0.0033 [+0.0025, +0.0042] | -0.0136 [-0.0153, -0.0119] |
| H0: single-network spectrum + LLᵀ map | (b2) three routes + gates (v5) | band | +0.0030 [+0.0026, +0.0034] | -0.0072 [-0.0078, -0.0066] |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | LLᵀ reference (v5) | test | -0.0010 [-0.0032, +0.0012] | +0.0044 [+0.0028, +0.0059] |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | LLᵀ reference (v5) | band | -0.0068 [-0.0080, -0.0055] | +0.0009 [+0.0003, +0.0015] |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0035 [-0.0052, -0.0018] | +0.0044 [+0.0028, +0.0059] |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0007 [+0.0001, +0.0014] | +0.0009 [+0.0003, +0.0015] |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | (b2) three routes + gates (v5) | test | -0.0035 [-0.0052, -0.0018] | -0.0096 [-0.0107, -0.0085] |
| bridge on b2: LLᵀ map (seeds + 8 physics components) | (b2) three routes + gates (v5) | band | +0.0007 [+0.0001, +0.0014] | -0.0062 [-0.0066, -0.0057] |
| bridge on b2: LLᵀ map (seeds + physics features) | LLᵀ reference (v5) | test | -0.0008 [-0.0032, +0.0017] | +0.0066 [+0.0049, +0.0081] |
| bridge on b2: LLᵀ map (seeds + physics features) | LLᵀ reference (v5) | band | -0.0077 [-0.0090, -0.0064] | +0.0026 [+0.0019, +0.0033] |
| bridge on b2: LLᵀ map (seeds + physics features) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0032 [-0.0047, -0.0018] | +0.0066 [+0.0049, +0.0081] |
| bridge on b2: LLᵀ map (seeds + physics features) | H0: (b2) spectrum + LLᵀ map, no training | band | -0.0002 [-0.0008, +0.0003] | +0.0026 [+0.0019, +0.0033] |
| bridge on b2: LLᵀ map (seeds + physics features) | (b2) three routes + gates (v5) | test | -0.0032 [-0.0047, -0.0018] | -0.0074 [-0.0087, -0.0062] |
| bridge on b2: LLᵀ map (seeds + physics features) | (b2) three routes + gates (v5) | band | -0.0002 [-0.0008, +0.0003] | -0.0045 [-0.0051, -0.0039] |
| bridge on b2: LLᵀ map from 8 physics components only | LLᵀ reference (v5) | test | +0.0012 [-0.0014, +0.0037] | +0.0067 [+0.0050, +0.0083] |
| bridge on b2: LLᵀ map from 8 physics components only | LLᵀ reference (v5) | band | -0.0075 [-0.0089, -0.0061] | -0.0001 [-0.0007, +0.0005] |
| bridge on b2: LLᵀ map from 8 physics components only | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0013 [-0.0022, -0.0004] | +0.0067 [+0.0050, +0.0083] |
| bridge on b2: LLᵀ map from 8 physics components only | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0000 [-0.0004, +0.0004] | -0.0001 [-0.0007, +0.0005] |
| bridge on b2: LLᵀ map from 8 physics components only | (b2) three routes + gates (v5) | test | -0.0013 [-0.0022, -0.0004] | -0.0074 [-0.0081, -0.0065] |
| bridge on b2: LLᵀ map from 8 physics components only | (b2) three routes + gates (v5) | band | +0.0000 [-0.0004, +0.0004] | -0.0072 [-0.0075, -0.0069] |
| bridge on b2: LLᵀ map from physics features only | LLᵀ reference (v5) | test | +0.0011 [-0.0015, +0.0037] | +0.0064 [+0.0047, +0.0080] |
| bridge on b2: LLᵀ map from physics features only | LLᵀ reference (v5) | band | -0.0057 [-0.0071, -0.0043] | +0.0013 [+0.0007, +0.0020] |
| bridge on b2: LLᵀ map from physics features only | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0013 [-0.0029, +0.0002] | +0.0064 [+0.0047, +0.0080] |
| bridge on b2: LLᵀ map from physics features only | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0018 [+0.0013, +0.0023] | +0.0013 [+0.0007, +0.0020] |
| bridge on b2: LLᵀ map from physics features only | (b2) three routes + gates (v5) | test | -0.0013 [-0.0029, +0.0002] | -0.0076 [-0.0088, -0.0065] |
| bridge on b2: LLᵀ map from physics features only | (b2) three routes + gates (v5) | band | +0.0018 [+0.0013, +0.0023] | -0.0058 [-0.0062, -0.0053] |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | LLᵀ reference (v5) | test | -0.0031 [-0.0048, -0.0015] | +0.0012 [+0.0007, +0.0018] |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | LLᵀ reference (v5) | band | -0.0059 [-0.0069, -0.0049] | +0.0002 [-0.0001, +0.0004] |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0056 [-0.0071, -0.0040] | +0.0012 [+0.0007, +0.0018] |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0016 [+0.0009, +0.0023] | +0.0002 [-0.0001, +0.0004] |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | (b2) three routes + gates (v5) | test | -0.0056 [-0.0071, -0.0040] | -0.0128 [-0.0143, -0.0113] |
| bridge on b2: LLᵀ map (seeds), physics spectrum + residual | (b2) three routes + gates (v5) | band | +0.0016 [+0.0009, +0.0023] | -0.0069 [-0.0074, -0.0064] |
| bridge on b2: each route's map + LLᵀ (seeds) | LLᵀ reference (v5) | test | -0.0028 [-0.0044, -0.0010] | +0.0015 [+0.0009, +0.0020] |
| bridge on b2: each route's map + LLᵀ (seeds) | LLᵀ reference (v5) | band | -0.0052 [-0.0062, -0.0043] | +0.0005 [+0.0003, +0.0008] |
| bridge on b2: each route's map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0052 [-0.0068, -0.0035] | +0.0015 [+0.0009, +0.0020] |
| bridge on b2: each route's map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0023 [+0.0015, +0.0030] | +0.0005 [+0.0003, +0.0008] |
| bridge on b2: each route's map + LLᵀ (seeds) | (b2) three routes + gates (v5) | test | -0.0052 [-0.0068, -0.0035] | -0.0126 [-0.0140, -0.0111] |
| bridge on b2: each route's map + LLᵀ (seeds) | (b2) three routes + gates (v5) | band | +0.0023 [+0.0015, +0.0030] | -0.0066 [-0.0071, -0.0061] |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | LLᵀ reference (v5) | test | -0.0003 [-0.0022, +0.0019] | +0.0050 [+0.0036, +0.0064] |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | LLᵀ reference (v5) | band | -0.0029 [-0.0042, -0.0017] | +0.0038 [+0.0032, +0.0044] |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0027 [-0.0048, -0.0005] | +0.0050 [+0.0036, +0.0064] |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0046 [+0.0036, +0.0055] | +0.0038 [+0.0032, +0.0044] |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | (b2) three routes + gates (v5) | test | -0.0027 [-0.0048, -0.0005] | -0.0090 [-0.0103, -0.0077] |
| bridge on a: physics map + LLᵀ (seeds + 8 physics components) | (b2) three routes + gates (v5) | band | +0.0046 [+0.0036, +0.0055] | -0.0033 [-0.0039, -0.0027] |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | LLᵀ reference (v5) | test | -0.0010 [-0.0031, +0.0011] | +0.0043 [+0.0028, +0.0058] |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | LLᵀ reference (v5) | band | -0.0060 [-0.0072, -0.0047] | +0.0009 [+0.0003, +0.0015] |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0034 [-0.0052, -0.0017] | +0.0043 [+0.0028, +0.0058] |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0015 [+0.0008, +0.0023] | +0.0009 [+0.0003, +0.0015] |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | (b2) three routes + gates (v5) | test | -0.0034 [-0.0052, -0.0017] | -0.0097 [-0.0108, -0.0086] |
| bridge on b2: physics map + LLᵀ (seeds + 8 physics components) | (b2) three routes + gates (v5) | band | +0.0015 [+0.0008, +0.0023] | -0.0062 [-0.0067, -0.0057] |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | LLᵀ reference (v5) | test | -0.0007 [-0.0032, +0.0017] | +0.0077 [+0.0060, +0.0093] |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | LLᵀ reference (v5) | band | -0.0076 [-0.0089, -0.0063] | +0.0037 [+0.0030, +0.0043] |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0032 [-0.0047, -0.0017] | +0.0077 [+0.0060, +0.0093] |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | H0: (b2) spectrum + LLᵀ map, no training | band | -0.0001 [-0.0007, +0.0005] | +0.0037 [+0.0030, +0.0043] |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | (b2) three routes + gates (v5) | test | -0.0032 [-0.0047, -0.0017] | -0.0063 [-0.0077, -0.0049] |
| bridge on b2: physics map + LLᵀ (seeds + physics features) | (b2) three routes + gates (v5) | band | -0.0001 [-0.0007, +0.0005] | -0.0035 [-0.0041, -0.0029] |
| bridge on b2: physics map + LLᵀ (physics features only) | LLᵀ reference (v5) | test | +0.0000 [-0.0023, +0.0024] | +0.0083 [+0.0066, +0.0100] |
| bridge on b2: physics map + LLᵀ (physics features only) | LLᵀ reference (v5) | band | -0.0057 [-0.0070, -0.0043] | +0.0042 [+0.0035, +0.0049] |
| bridge on b2: physics map + LLᵀ (physics features only) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0024 [-0.0039, -0.0010] | +0.0083 [+0.0066, +0.0100] |
| bridge on b2: physics map + LLᵀ (physics features only) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0018 [+0.0013, +0.0024] | +0.0042 [+0.0035, +0.0049] |
| bridge on b2: physics map + LLᵀ (physics features only) | (b2) three routes + gates (v5) | test | -0.0024 [-0.0039, -0.0010] | -0.0057 [-0.0070, -0.0044] |
| bridge on b2: physics map + LLᵀ (physics features only) | (b2) three routes + gates (v5) | band | +0.0018 [+0.0013, +0.0024] | -0.0029 [-0.0034, -0.0024] |
| bridge on J: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | test | -0.0005 [-0.0018, +0.0010] | +0.0006 [-0.0002, +0.0013] |
| bridge on J: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | band | -0.0001 [-0.0009, +0.0006] | +0.0002 [-0.0000, +0.0005] |
| bridge on J: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0030 [-0.0057, -0.0002] | +0.0006 [-0.0002, +0.0013] |
| bridge on J: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0074 [+0.0058, +0.0089] | +0.0002 [-0.0000, +0.0005] |
| bridge on J: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | test | -0.0030 [-0.0057, -0.0002] | -0.0135 [-0.0153, -0.0118] |
| bridge on J: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | band | +0.0074 [+0.0058, +0.0089] | -0.0069 [-0.0076, -0.0062] |
| bridge on J2: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | test | -0.0025 [-0.0036, -0.0013] | +0.0002 [-0.0003, +0.0007] |
| bridge on J2: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | band | -0.0029 [-0.0035, -0.0024] | +0.0000 [-0.0002, +0.0002] |
| bridge on J2: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0049 [-0.0072, -0.0025] | +0.0002 [-0.0003, +0.0007] |
| bridge on J2: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0046 [+0.0034, +0.0058] | +0.0000 [-0.0002, +0.0002] |
| bridge on J2: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | test | -0.0049 [-0.0072, -0.0025] | -0.0138 [-0.0156, -0.0121] |
| bridge on J2: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | band | +0.0046 [+0.0034, +0.0058] | -0.0071 [-0.0077, -0.0065] |
| bridge on P: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | test | -0.0034 [-0.0050, -0.0016] | +0.0001 [-0.0004, +0.0006] |
| bridge on P: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | band | -0.0066 [-0.0075, -0.0057] | -0.0003 [-0.0006, -0.0001] |
| bridge on P: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0058 [-0.0080, -0.0036] | +0.0001 [-0.0004, +0.0006] |
| bridge on P: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0009 [-0.0000, +0.0019] | -0.0003 [-0.0006, -0.0001] |
| bridge on P: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | test | -0.0058 [-0.0080, -0.0036] | -0.0139 [-0.0155, -0.0124] |
| bridge on P: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | band | +0.0009 [-0.0000, +0.0019] | -0.0074 [-0.0080, -0.0068] |
| bridge on PR: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | test | -0.0003 [-0.0017, +0.0010] | +0.0011 [+0.0005, +0.0016] |
| bridge on PR: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | band | -0.0013 [-0.0022, -0.0005] | -0.0004 [-0.0007, -0.0001] |
| bridge on PR: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0027 [-0.0048, -0.0005] | +0.0011 [+0.0005, +0.0016] |
| bridge on PR: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0062 [+0.0051, +0.0075] | -0.0004 [-0.0007, -0.0001] |
| bridge on PR: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | test | -0.0027 [-0.0048, -0.0005] | -0.0130 [-0.0144, -0.0115] |
| bridge on PR: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | band | +0.0062 [+0.0051, +0.0075] | -0.0075 [-0.0080, -0.0069] |
| bridge on S: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | test | -0.0025 [-0.0041, -0.0010] | +0.0003 [-0.0003, +0.0010] |
| bridge on S: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | band | -0.0025 [-0.0035, -0.0014] | +0.0003 [+0.0000, +0.0006] |
| bridge on S: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0050 [-0.0073, -0.0025] | +0.0003 [-0.0003, +0.0010] |
| bridge on S: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0050 [+0.0039, +0.0062] | +0.0003 [+0.0000, +0.0006] |
| bridge on S: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | test | -0.0050 [-0.0073, -0.0025] | -0.0137 [-0.0154, -0.0120] |
| bridge on S: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | band | +0.0050 [+0.0039, +0.0062] | -0.0068 [-0.0074, -0.0062] |
| bridge on a: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | test | -0.0024 [-0.0039, -0.0009] | +0.0012 [+0.0007, +0.0018] |
| bridge on a: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | band | -0.0046 [-0.0056, -0.0037] | +0.0005 [+0.0002, +0.0007] |
| bridge on a: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0049 [-0.0066, -0.0031] | +0.0012 [+0.0007, +0.0018] |
| bridge on a: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0028 [+0.0021, +0.0037] | +0.0005 [+0.0002, +0.0007] |
| bridge on a: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | test | -0.0049 [-0.0066, -0.0031] | -0.0128 [-0.0142, -0.0114] |
| bridge on a: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | band | +0.0028 [+0.0021, +0.0037] | -0.0066 [-0.0072, -0.0061] |
| bridge on b2: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | test | -0.0029 [-0.0045, -0.0012] | +0.0014 [+0.0009, +0.0020] |
| bridge on b2: physics map + LLᵀ (seeds) | LLᵀ reference (v5) | band | -0.0053 [-0.0063, -0.0044] | +0.0004 [+0.0002, +0.0007] |
| bridge on b2: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0053 [-0.0070, -0.0037] | +0.0014 [+0.0009, +0.0020] |
| bridge on b2: physics map + LLᵀ (seeds) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0022 [+0.0015, +0.0029] | +0.0004 [+0.0002, +0.0007] |
| bridge on b2: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | test | -0.0053 [-0.0070, -0.0037] | -0.0126 [-0.0140, -0.0112] |
| bridge on b2: physics map + LLᵀ (seeds) | (b2) three routes + gates (v5) | band | +0.0022 [+0.0015, +0.0029] | -0.0067 [-0.0072, -0.0062] |
| parareal: coarse predicts, fine fills in (gated) | LLᵀ reference (v5) | test | +0.0090 [+0.0065, +0.0117] | +0.0150 [+0.0132, +0.0167] |
| parareal: coarse predicts, fine fills in (gated) | LLᵀ reference (v5) | band | -0.0004 [-0.0018, +0.0009] | +0.0086 [+0.0079, +0.0092] |
| parareal: coarse predicts, fine fills in (gated) | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0066 [+0.0053, +0.0080] | +0.0150 [+0.0132, +0.0167] |
| parareal: coarse predicts, fine fills in (gated) | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0071 [+0.0062, +0.0079] | +0.0086 [+0.0079, +0.0092] |
| parareal: coarse predicts, fine fills in (gated) | (b2) three routes + gates (v5) | test | +0.0066 [+0.0053, +0.0080] | +0.0010 [+0.0006, +0.0013] |
| parareal: coarse predicts, fine fills in (gated) | (b2) three routes + gates (v5) | band | +0.0071 [+0.0062, +0.0079] | +0.0015 [+0.0013, +0.0017] |
| pooled shots (b2 routes) | LLᵀ reference (v5) | test | +0.0002 [-0.0021, +0.0024] | +0.0131 [+0.0114, +0.0147] |
| pooled shots (b2 routes) | LLᵀ reference (v5) | band | -0.0084 [-0.0097, -0.0072] | +0.0062 [+0.0056, +0.0068] |
| pooled shots (b2 routes) | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0023 [-0.0037, -0.0008] | +0.0131 [+0.0114, +0.0147] |
| pooled shots (b2 routes) | H0: (b2) spectrum + LLᵀ map, no training | band | -0.0009 [-0.0014, -0.0004] | +0.0062 [+0.0056, +0.0068] |
| pooled shots (b2 routes) | (b2) three routes + gates (v5) | test | -0.0023 [-0.0037, -0.0008] | -0.0010 [-0.0012, -0.0007] |
| pooled shots (b2 routes) | (b2) three routes + gates (v5) | band | -0.0009 [-0.0014, -0.0004] | -0.0009 [-0.0011, -0.0008] |
| single network, three ways through | LLᵀ reference (v5) | test | +0.0058 [+0.0030, +0.0085] | +0.0154 [+0.0136, +0.0171] |
| single network, three ways through | LLᵀ reference (v5) | band | -0.0045 [-0.0059, -0.0031] | +0.0086 [+0.0080, +0.0093] |
| single network, three ways through | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0033 [+0.0025, +0.0042] | +0.0154 [+0.0136, +0.0171] |
| single network, three ways through | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0030 [+0.0026, +0.0034] | +0.0086 [+0.0080, +0.0093] |
| single network, three ways through | (b2) three routes + gates (v5) | test | +0.0033 [+0.0025, +0.0042] | +0.0013 [+0.0011, +0.0016] |
| single network, three ways through | (b2) three routes + gates (v5) | band | +0.0030 [+0.0026, +0.0034] | +0.0015 [+0.0014, +0.0016] |
| shared first 96 m | LLᵀ reference (v5) | test | +0.0056 [+0.0030, +0.0082] | +0.0153 [+0.0136, +0.0171] |
| shared first 96 m | LLᵀ reference (v5) | band | -0.0056 [-0.0069, -0.0043] | +0.0083 [+0.0077, +0.0090] |
| shared first 96 m | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0032 [+0.0016, +0.0046] | +0.0153 [+0.0136, +0.0171] |
| shared first 96 m | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0019 [+0.0013, +0.0026] | +0.0083 [+0.0077, +0.0090] |
| shared first 96 m | (b2) three routes + gates (v5) | test | +0.0032 [+0.0016, +0.0046] | +0.0013 [+0.0010, +0.0015] |
| shared first 96 m | (b2) three routes + gates (v5) | band | +0.0019 [+0.0013, +0.0026] | +0.0012 [+0.0011, +0.0014] |
| joint (b2) + LLᵀ head, end to end | LLᵀ reference (v5) | test | +0.0010 [-0.0012, +0.0032] | +0.0027 [+0.0015, +0.0039] |
| joint (b2) + LLᵀ head, end to end | LLᵀ reference (v5) | band | -0.0005 [-0.0017, +0.0007] | -0.0007 [-0.0012, -0.0003] |
| joint (b2) + LLᵀ head, end to end | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0014 [-0.0040, +0.0013] | +0.0027 [+0.0015, +0.0039] |
| joint (b2) + LLᵀ head, end to end | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0070 [+0.0056, +0.0084] | -0.0007 [-0.0012, -0.0003] |
| joint (b2) + LLᵀ head, end to end | (b2) three routes + gates (v5) | test | -0.0014 [-0.0040, +0.0013] | -0.0113 [-0.0123, -0.0102] |
| joint (b2) + LLᵀ head, end to end | (b2) three routes + gates (v5) | band | +0.0070 [+0.0056, +0.0084] | -0.0078 [-0.0084, -0.0073] |
| joint run, physics part alone | LLᵀ reference (v5) | test | +0.0705 [+0.0668, +0.0744] | +0.0239 [+0.0222, +0.0256] |
| joint run, physics part alone | LLᵀ reference (v5) | band | +0.0651 [+0.0631, +0.0669] | +0.0185 [+0.0177, +0.0192] |
| joint run, physics part alone | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0681 [+0.0644, +0.0719] | +0.0239 [+0.0222, +0.0256] |
| joint run, physics part alone | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0725 [+0.0708, +0.0742] | +0.0185 [+0.0177, +0.0192] |
| joint run, physics part alone | (b2) three routes + gates (v5) | test | +0.0681 [+0.0644, +0.0719] | +0.0099 [+0.0092, +0.0106] |
| joint run, physics part alone | (b2) three routes + gates (v5) | band | +0.0725 [+0.0708, +0.0742] | +0.0114 [+0.0110, +0.0117] |
| joint, with the physics also fitting the data alone | LLᵀ reference (v5) | test | -0.0002 [-0.0021, +0.0018] | +0.0026 [+0.0014, +0.0037] |
| joint, with the physics also fitting the data alone | LLᵀ reference (v5) | band | -0.0026 [-0.0035, -0.0017] | -0.0016 [-0.0020, -0.0012] |
| joint, with the physics also fitting the data alone | H0: (b2) spectrum + LLᵀ map, no training | test | -0.0026 [-0.0046, -0.0006] | +0.0026 [+0.0014, +0.0037] |
| joint, with the physics also fitting the data alone | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0049 [+0.0038, +0.0060] | -0.0016 [-0.0020, -0.0012] |
| joint, with the physics also fitting the data alone | (b2) three routes + gates (v5) | test | -0.0026 [-0.0046, -0.0006] | -0.0114 [-0.0125, -0.0104] |
| joint, with the physics also fitting the data alone | (b2) three routes + gates (v5) | band | +0.0049 [+0.0038, +0.0060] | -0.0087 [-0.0093, -0.0082] |
| joint (physics also fits alone), physics part alone | LLᵀ reference (v5) | test | +0.0172 [+0.0144, +0.0202] | +0.0167 [+0.0150, +0.0185] |
| joint (physics also fits alone), physics part alone | LLᵀ reference (v5) | band | +0.0068 [+0.0053, +0.0083] | +0.0102 [+0.0095, +0.0109] |
| joint (physics also fits alone), physics part alone | H0: (b2) spectrum + LLᵀ map, no training | test | +0.0148 [+0.0129, +0.0167] | +0.0167 [+0.0150, +0.0185] |
| joint (physics also fits alone), physics part alone | H0: (b2) spectrum + LLᵀ map, no training | band | +0.0143 [+0.0132, +0.0153] | +0.0102 [+0.0095, +0.0109] |
| joint (physics also fits alone), physics part alone | (b2) three routes + gates (v5) | test | +0.0148 [+0.0129, +0.0167] | +0.0027 [+0.0023, +0.0031] |
| joint (physics also fits alone), physics part alone | (b2) three routes + gates (v5) | band | +0.0143 [+0.0132, +0.0153] | +0.0031 [+0.0029, +0.0033] |

## Route outputs inside the multi-route runs

| arm/route | test spectrum / map | band spectrum / map |
|---|---|---|
| J2__R1 | 0.0780 / 0.1021 | 0.0770 / 0.0961 |
| J2__R2 | 0.1245 / 0.1052 | 0.1276 / 0.1003 |
| J2__R3 | 0.1314 / 0.1022 | 0.1333 / 0.0968 |
| J__R1 | 0.1330 / 0.1129 | 0.1371 / 0.1086 |
| J__R2 | 0.1403 / 0.1191 | 0.1444 / 0.1145 |
| J__R3 | 0.1361 / 0.1048 | 0.1402 / 0.0994 |
| PR__R1 | 0.0686 / 0.0965 | 0.0687 / 0.0905 |
| PR__R2 | 0.1228 / 0.1033 | 0.1226 / 0.0981 |
| P__R1 | 0.0817 / 0.1002 | 0.0863 / 0.0951 |
| P__R2 | 0.0676 / 0.0978 | 0.0669 / 0.0906 |
| P__R3 | 0.1212 / 0.1037 | 0.1212 / 0.0983 |
| S__R1 | 0.0690 / 0.0989 | 0.0688 / 0.0925 |
| S__R2 | 0.1162 / 0.1075 | 0.1175 / 0.1023 |
| S__R3 | 0.1198 / 0.1068 | 0.1188 / 0.1021 |
| T__R1 | 0.0699 / 0.0992 | 0.0681 / 0.0929 |
| T__R2 | 0.1270 / 0.1059 | 0.1307 / 0.1000 |
| T__R3 | 0.1473 / 0.1066 | 0.1483 / 0.1014 |

## Parareal: learned fine-correction gate and one-segment surprise along the fibre (seed means)

| sync z (m) | 19 | 38 | 58 | 77 | 96 | 116 | 135 | 154 | 173 | 192 | 212 | 231 | 250 | 270 | 289 | 308 | 327 | 346 | 366 | 385 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gate g | 0.30 | 0.19 | 0.41 | 0.34 | 0.11 | 0.00 | 0.79 | 0.91 | 0.29 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| surprise | 0.037 | 0.132 | 0.144 | 0.142 | 0.080 | 0.040 | 0.050 | 0.078 | 0.039 | 0.018 | 0.026 | 0.012 | 0.013 | 0.010 | 0.008 | 0.006 | 0.006 | 0.006 | 0.006 | 0.011 |

## Pooled shots: learned route weights

| seed | R1 | R2 | R3 |
|---|---|---|---|
| P_s0 | 0.394 | 0.596 | 0.010 |
| P_s1 | 0.504 | 0.489 | 0.007 |
| P_s2 | 0.349 | 0.646 | 0.005 |
