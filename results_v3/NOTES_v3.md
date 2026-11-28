# v3 run notes (2026-11-10, started 10:22)

Live notes in chronological order. The summary is `SUMMARY_v3.md`.

## 10:22–10:28: Stage 0 — how much of the map error is shot noise?

Val map RMSE of the three v2 ABC checkpoints against the number of simulated shots (mean of 3 seeds):

| shots | 256 | 1024 | 2048 | 4096 | ∞ (fit) |
|---|---|---|---|---|---|
| map RMSE | 0.1051 | 0.1018 | 0.1013 | 0.1009 | **0.1007 ± 0.0003** |
| spectrum RMSE | 0.0698 | 0.0696 | 0.0696 | 0.0696 | 0.0696 ± 0.0005 |

- **Shot noise is almost none of the map error.** The fit map_RMSE² = e0² + c/N gives e0 = 0.1007 (c ≈ 0.235). Going from 1024 shots to infinitely many removes 0.0011 of 0.1018.
- **Removing the 0.016 data noise floor as well gives 0.0994.** The MLP is at 0.0965 with the same data noise in it.
- **Consequence for this run:** a deterministic (noise-free) forward model cannot close the map gap just by removing sampling noise. It can only help if noise-free gradients let training find a better model, or if it makes richer noise models cheap.
- Plot: `shots_vs_rmse.png`.

## 10:28–10:34: Stage 1 and 2 unit tests

**Tangent check.** Hand-written JVPs (filter, Kerr, branch) against central finite differences in float64: relative error ≤ 1.3e-8 through 30, 70 and all 154 layers. The mean path matches the plain network to 4e-15.

**The top-128-bin basis fails the linear-regime test; all 297 band bins pass.**
- The ranking (input noise × analytic MI gain) keeps 39% of the in-band noise power and only 34% of the detector-window bins. At 10 m its map is 0.150 away from Monte Carlo.
- With all 297 bins in ±12 nm: 0.006 at 10 m, inside the Monte Carlo noise of 0.010. I use this basis from here on (595 columns).

**LNA against 4096-shot Monte Carlo along the fibre** (6 val cases, detector noise off, all-bin basis):

| distance | 10 m | 27.5 m | 55 m | 97.5 m | 127.5 m | 150 m | 200 m | 385 m |
|---|---|---|---|---|---|---|---|---|
| map gap, ABC as trained | 0.006 | 0.014 | 0.029 | 0.040 | 0.051 | 0.119 | 0.187 | 0.290 |
| map gap, corrections off | 0.007 | 0.020 | 0.040 | 0.201 | 0.270 | 0.322 | 0.332 | 0.401 |
| LNA / MC power, ABC as trained | 1.00 | 1.00 | 1.01 | 1.03 | 1.06 | 10.8 | 82 | 1,784 |
| LNA / MC power, corrections off | 1.00 | 1.01 | 1.03 | 1.51 | 5.6 | 15 | 62 | 145,000 |
| MC vs MC floor | 0.010 | 0.010 | 0.011 | 0.011 | 0.011 | 0.011 | 0.011 | 0.010 |

- **Measured switch point z* = layer 11 (27.5 m, 7% of the fibre).** That is the deepest point where the LNA map stays within twice the Monte Carlo noise.
- **Beyond ~100 m the LNA is not a small error, it is a different regime.** The calibrated model has γP0 ≈ 50 /km and strong input noise, so noise-driven MI saturates early. The linearised fluctuations keep growing exponentially: the LNA output power is 10³–10⁵ times the Monte Carlo power at the fibre end.
- In the trained ABC model the blow-up starts right at layer 51, where the learned branch begins. The branch reads log|A|² of the field, and on the noise-free mean field most band bins are nearly empty, so its tangent is very large there.

**Sigma-point cone against 4096-shot Monte Carlo** (10 val cases, full fibre, detector noise on):

| model | switch layer | top-32 variance kept | map gap to MC | spectrum gap to MC |
|---|---|---|---|---|
| corrections off, UT | 11 | 48% | 0.046 | 0.032 |
| corrections off, UT | 22 | 82% | 0.043 | 0.026 |
| corrections off, UT | 51 | 99.7% | 0.281 | 0.242 |
| corrections off, secant + Gaussian closure | 11 | 48% | 0.052 | 0.038 |
| ABC as trained, UT | 11 | 32% | 0.038 | 0.022 |
| ABC as trained, UT | 22 | 56% | 0.039 | 0.027 |
| ABC as trained, UT | 51 | 91% | 0.047 | 0.028 |
| end-to-end LNA, corrections off / ABC | — | — | 0.383 / 0.278 | 4.9e4 / 670 |
| MC vs MC floor | — | — | 0.011 | — |

- **The sigma cone does not reproduce Monte Carlo within noise** (gap 0.04 against a floor of 0.011), but it is 6–8× closer than the end-to-end LNA and finite everywhere.
- **Against the data it starts close to Monte Carlo:** on these 10 cases the untrained sigma model (k* = 11) has map RMSE 0.104 against 0.099 for the same parameters with Monte Carlo.
- **The trade-off in k\*:** early switching keeps the LNA valid but the noise is still spread over hundreds of directions (32 keep 32–48%). Late switching makes the factor low-rank but the LNA is already wrong.
- **My secant + Gaussian-closure variant was worse than the plain unscented transform** in every setting, so I did not train it.
- I train with k* = 11, the measured z*.

## 10:35: training started (LNA and SIGMA together, 60 min each)

- Untrained starting points on val: LNA 0.145 / 0.122 after the scale refit; SIGMA 0.073 / 0.108. The v2 ABC with 2048 shots is 0.069 / 0.101.

## 11:36: round 1 finished (LNA and SIGMA, 60 min each, 300 cases, 1 seed)

**LNA, end to end: failed, as the unit test predicted.**
- **Val: spectrum 0.1256, map 0.1172** (best at step 1325 of 1362). That is worse than predicting the training mean (0.0846 / 0.0988).
- **It converged to a trivial solution.** To stop the linearised fluctuations from blowing up, training drove the model to:
  - a global scale of e^−11 with a background of 0.088, so the spectrum is mostly a constant;
  - detector noise 0.35 (it was 0.018), which makes the map nearly the identity;
  - free filters with ±50 dB of net gain and loss.
  - γP0 stayed at 49.9 /km, held by the prior.
- **Gradients were small, not explosive:** median ‖g‖ 0.5, one step above 1e3 (max 1.4e4), no skipped steps. The loss surface is flat because the output is dominated by background and detector noise.
- The same parameters run with Monte Carlo shots score 0.151 / 0.118, so this is not a usable model in either mode.

**Sigma-point cone (k\* = 11, 65 paths): trains stably, memorises the training maps, and doesn't generalise.**
- **Val (deterministic): spectrum 0.0706, map 0.1051** (best at step 1100 of 1824). It started at 0.0728 / 0.1081.
- **Same parameters with 2048 Monte Carlo shots: 0.0691 / 0.1006.** The v2 ABC it started from scores 0.0694 / 0.1015. So one hour of sigma training moved the Monte Carlo model's map by 0.001.
- **Gradients were the calmest of any free-layer model so far:** median 4.9, max 19, 0% above 1e3. Chaos score 2.8 (the fibre is 4.9).
- **Train and val split apart completely** (first 100 training cases, `sigma_train_vs_val.json`):

| | train map, sigma | train map, 1024 MC shots | val map, sigma | val map, 1024 MC shots |
|---|---|---|---|---|
| v2 ABC start | 0.099 | 0.093 | 0.108 | 0.102 |
| SIGMA, end of training | **0.054** | 0.082 | 0.106 | 0.101 |

- **Reading:** with noise-free gradients the network *can* fit case-specific map structure, which Monte Carlo training never did (its training map error stayed near 0.093–0.098). Part of that fit is real in the sense that it carries over to Monte Carlo on the same cases (0.093 → 0.082). None of it carries over to new cases. The 4.5 M-parameter branch memorises 300 maps.
- **Decision:** the informative next experiment is the same sigma training on the 2,989-case set, where memorising is much harder. I added it as SIGMA_3K (42 min, after the 65-shot control, which I shortened to 35 min to make room). SIGMA_PLUS runs alongside for 60 min.

## 12:13: matched-compute control finished (MC65: ABC trained with 65 random shots, 35 min, 1,251 steps)

- **Val at 2048 shots: 0.0693 / 0.1021. Val at 65 shots: 0.0696 / 0.1179.** Best val came at step 200 and never improved after.
- **At equal inference cost (65 paths per case), sigma points are clearly better than random shots on maps:** 0.1051 against 0.1179. The spectrum is the same (0.0706 vs 0.0696).
- **At high shot count the three trainings are indistinguishable on val maps:** v2 ABC 0.1013–0.1015, SIGMA's parameters 0.1006, MC65's parameters 0.1021 (all at 2048 shots; Monte Carlo evaluation noise is about ±0.0005).
- **Training with 65 random shots also drifts toward the training set,** but slowly: training map error 0.102 → 0.088 in 1,251 steps (measured with the same 65 noisy shots), against 0.099 → 0.054 for the sigma cone.
- Gradients: median 4.6, max 17, 0% above 1e3. Chaos score 3.0. No blow-up; the fixed-reference DEL and the γP0 prior held γP0 at 49.8–50.1 /km in every v3 run.
- The control ran 1,251 steps against SIGMA's 1,824 (same batch, same paths per case).

## 12:40: SIGMA_PLUS finished (sigma cone + technical-noise columns, 60 min, 911 steps)

- **Val: 0.0708 / 0.1051** (best at step 600), the same as the plain sigma cone (0.0706 / 0.1051). With 2048 Monte Carlo shots its parameters score 0.0701 / 0.1013.
- **The technical-noise levels all grew from their small initial values:**

| source | initial | learned |
|---|---|---|
| seed amplitude jitter | 2% | 6.8% |
| seed phase jitter | 0.02 rad | 0.08 rad |
| pump timing jitter | 0.10 ps | 0.12 ps |
| pump centre-frequency jitter | 0.010 rad/ps | 0.012 rad/ps |
| pump duration jitter | 1% | 2.4% |

- **They did not help on val.** The training map error fell as in SIGMA (0.067 at the end), so I can't tell from this run whether the grown σ values are physical or part of the memorisation.
- Gradients: median 5.0, max 17, 0% above 1e3. Chaos score 2.9.
- **It got half the steps of SIGMA (911 vs 1,824).** From 12:13 to 12:40 it shared the GPU with SIGMA_3K, the two together needed more than the 16 GB of GPU memory, and both ran 3–6× slower.

## 12:41–12:48: SIGMA_3K interruption

- SIGMA_3K had done only 150 steps in 27 min because of the memory contention above. I stopped it to resume from its checkpoint with a longer budget.
- **The resume crashed three times on a bug in my new training script** (the saved random-generator state was loaded onto the GPU). Fixed in one line; 7 minutes lost. It resumed at 12:48 from step 101 and now runs alone at 1.26 s/step with a 45 min total budget (ends ~13:12).

## 13:12–13:21: SIGMA_3K finished; test scored once; analysis

- **SIGMA_3K (sigma cone, 2,989 cases, 45 min, 1,236 steps): val 0.0591 / 0.1022,** best at the last step, so still improving. Training error at the end was 0.052 / 0.097: no memorisation of maps at this size.
- Its parameters run with 2048 Monte Carlo shots: 0.0630 / 0.1005. Gradients: median 3.6, max 13, 0% above 1e3. Chaos score 2.5.
- **Against v2's Monte Carlo-trained ABC on the same data** (val 0.0584 / 0.0987): equal spectrum, worse map, with about two thirds of the training samples.
- **Test set scored once at 13:13–13:20** (`test_results.json`). Test agrees with val in every ranking. Full table in `metrics_v3.md` and `SUMMARY_v3.md`.
- Keep-awake helper released at the end.
