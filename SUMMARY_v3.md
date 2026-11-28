# v3 run: statistics propagation for the correlation maps

**Run window and outputs:**
- **Window:** 2026-11-10 10:22 → 13:23, the full 3 hours.
- **Where things are:** live reasoning in `results_v3/NOTES_v3.md`, choices in `ASSUMPTIONS.md` items 50–64, all outputs in `results_v3/`.
- **Base model:** every v3 model starts from the v2 `ABC_s0` checkpoint, with the +0.8 nm axis, the same detector model and the same 300/100/200 split.
- **Seeds:** every new model is **1 seed**.
- **Test set:** scored once, at 13:13–13:20, after all training.
- **Error format:** RMSE on the [0,1] scales.

## Bottom line

1. **Shot noise is not the map problem.** Extrapolated to infinitely many shots, ABC's map error is 0.1007 on val (0.0961 on test), against 0.1013 (0.0968) at 2,048 shots. The MLP is at 0.0965 (0.0923). Statistics propagation therefore could not close the gap by removing sampling noise, and it didn't.
2. **The pure LNA does not work for this system.** It matches Monte Carlo only for the first 27.5 m of the 385 m fibre. After that noise-driven MI saturates and the linearised fluctuations overshoot by factors of 10³–10⁵. Trained end to end it collapses to a trivial predictor: test 0.135 / 0.113, worse than predicting the training mean.
3. **The sigma-point cone works as a method, but did not improve the maps.**
   - It trains with the calmest gradients of any model so far (none above 1e3), stays less chaotic than the fibre, and with 65 paths per case it beats 65 random shots on maps (test 0.1006 vs 0.1145).
   - Its map error is still above ABC with many shots (test 0.1006 vs 0.0968) and above the MLP (0.0923).
4. **The most useful finding: with noise-free gradients the network can fit the maps, and at 300 cases it memorises them.** The sigma model's training map error fell from 0.099 to 0.054 while val stayed at 0.105. Monte Carlo training never fitted the training maps (about 0.093).
5. **With 2,989 cases the memorisation goes away but the map gap stays.** The sigma cone reaches test 0.0588 / 0.0974. The MLP on the same data is at 0.0639 / 0.0816, and v2's Monte Carlo-trained ABC at 0.0587 / 0.0939. So more data fixes the overfitting but not the map error, at least in this short run (still improving at its last step).

## Stage 0: how much of the map error is shot noise?

Three v2 ABC checkpoints, mean over seeds:

| shots | 256 | 1024 | 2048 | 4096 | ∞ (fit e0) | ∞, data noise floor (0.016) removed | MLP |
|---|---|---|---|---|---|---|---|
| val map RMSE | 0.1051 | 0.1018 | 0.1013 | 0.1009 | **0.1007 ± 0.0003** | 0.0994 | 0.0965 |
| test map RMSE | 0.1008 | 0.0973 | 0.0968 | 0.0964 | **0.0961 ± 0.0001** | 0.0948 | 0.0923 |

- The fit map_RMSE² = e0² + c/N describes the points well (c ≈ 0.235).
- The spectrum error does not depend on shots at all (0.0696 on val at every N).
- The MLP's numbers contain the same data noise, so the fair comparison is e0 against the MLP: ABC is behind by 0.004 on both val and test.
- Plot: `results_v3/shots_vs_rmse.png`.

## Stage 1: pure LNA

**Implementation.**
- Mean field: the ABC network with no noise.
- Fluctuations: real tangent columns pushed through every layer with hand-written JVPs (filter, Kerr step, learned branch).
- Output: Gaussian intensity statistics at the detector.
- Check: the tangents agree with finite differences to 1e-8 through all 154 layers.

**Unit test (LNA vs 2 × 4,096-shot Monte Carlo, detector noise off):**

| distance | 10 m | 27.5 m | 55 m | 127.5 m | 200 m | 385 m |
|---|---|---|---|---|---|---|
| map gap, ABC as trained | 0.006 | 0.014 | 0.029 | 0.051 | 0.187 | 0.290 |
| map gap, learned corrections off | 0.007 | 0.020 | 0.040 | 0.270 | 0.332 | 0.401 |
| LNA / MC detected power, ABC as trained | 1.00 | 1.00 | 1.01 | 1.06 | 82 | 1,784 |
| Monte Carlo noise floor (MC vs MC) | 0.010 | 0.010 | 0.011 | 0.011 | 0.011 | 0.010 |

- **Measured switch point: z\* = 27.5 m (layer 11).** It passes within Monte Carlo noise at 10 m, so the implementation is right; the approximation itself runs out early.
- **The brief's top-128-bin basis fails even at 10 m** (gap 0.150). Its ranking leaves out two thirds of the detector-window bins. All 297 bins within ±12 nm pass, so I used those (595 columns).
- **Why it breaks:** the calibrated model has γP0 ≈ 50 /km and strong input noise, so the MI is noise-driven and saturates within the first quarter of the fibre. A linearisation around the noise-free field cannot saturate.

**Training (300 cases, 60 min, 1,362 steps):**

| | val spectrum | val map | test spectrum | test map |
|---|---|---|---|---|
| LNA, end to end | 0.1256 | 0.1172 | 0.1348 | 0.1133 |
| predict training mean (v1) | 0.0846 | 0.0988 | 0.0858 | 0.0939 |

- It converged to a trivial solution: a near-constant spectrum (scale e^−11 plus background), detector noise 20× larger so the map is close to the identity, and ±50 dB of gain and loss in the free filters.
- Gradients: median 0.5, one step above 1e3. Chaos score 5.2. γP0 held at 49.9 /km.
- Plot: `results_v3/lna_vs_mc.png`.

## Stage 2: sigma-point cone

**Implementation.**
- LNA up to k\* = layer 11.
- The top 32 directions of the covariance factor there (rotation detached) give 65 sigma points (κ = 1, fixed weights).
- All 65 paths go through the remaining 143 layers of the full nonlinear network.
- The DEL penalty (λ = 0.1, MI band, fixed reference γP0 = 49.99 /km) is applied to each path.

**Unit test (10 val cases, vs 2 × 4,096-shot Monte Carlo):**

| setting | switch layer | variance kept by 32 directions | map gap to MC | spectrum gap to MC |
|---|---|---|---|---|
| learned corrections off | 11 | 48% | 0.046 | 0.032 |
| learned corrections off | 22 | 82% | 0.043 | 0.026 |
| learned corrections off | 51 (1/3 depth) | 99.7% | 0.281 | 0.242 |
| ABC as trained | 11 | 32% | 0.038 | 0.022 |
| Monte Carlo noise floor | — | — | 0.011 | — |

- The sigma maps are about 0.04 from Monte Carlo, not within its noise. Switching at 1/3 depth is far worse for the uncorrected physics, because the LNA has already failed there.
- The cost of switching early is that the noise is still spread over hundreds of directions, so 32 of them keep only a third to a half of the variance.

**Training results** (300 cases unless stated):

| model | val spec | val map | test spec | test map | median ‖g‖ | steps ‖g‖ > 1e3 | chaos score |
|---|---|---|---|---|---|---|---|
| v2 ABC, 2048 shots (3 seeds) | 0.0696 | 0.1013 | 0.0682 | 0.0968 | 4.9 | 4.5% | 3.1 |
| **Sigma cone, 65 paths** | 0.0706 | 0.1051 | 0.0702 | 0.1006 | 5.0 | 0% | 2.8 |
| — its parameters run with 2048 MC shots | 0.0691 | 0.1006 | 0.0690 | 0.0956 | | | |
| Sigma cone + technical-noise columns | 0.0708 | 0.1051 | 0.0709 | 0.1003 | 5.0 | 0% | 2.9 |
| — its parameters run with 2048 MC shots | 0.0701 | 0.1013 | 0.0698 | 0.0963 | | | |
| Control: ABC trained with 65 random shots, run with 65 shots | 0.0696 | 0.1179 | 0.0696 | 0.1145 | 4.6 | 0% | 3.0 |
| — the same control run with 2048 shots | 0.0693 | 0.1021 | 0.0691 | 0.0976 | | | |
| MLP (v2, 3 seeds) | 0.0799 | 0.0965 | 0.0767 | 0.0923 | | | |
| **2,989 cases:** sigma cone | 0.0591 | 0.1022 | 0.0588 | 0.0974 | 3.6 | 0% | 2.5 |
| 2,989 cases: v2 ABC, Monte Carlo training | 0.0584 | 0.0987 | 0.0587 | 0.0939 | 5.1 | 0.4% | 3.1 |
| 2,989 cases: MLP (v2, 3 seeds) | 0.0601 | 0.0863 | 0.0639 | 0.0816 | | | |

Chaos score: log growth of a small perturbation through the trained network; the physical fibre model is 4.9.

**What worked.**
- **Stability.** No v3 run had a blow-up. The fixed-reference DEL and the γP0 prior kept γP0 at 49.8–50.1 /km in every run, which is the fix v2 pointed to. The sigma runs had no step above 1e3; v2's ABC runs averaged 4.5%.
- **Sample efficiency at inference.** 65 sigma points give a much better map than 65 random shots (test 0.1006 vs 0.1145), equivalent to about 256 random shots on the Stage 0 curve (0.1008 on test).
- **Sigma training slightly improved the model as a Monte Carlo simulator.** Run with 2,048 shots, the sigma-trained parameters score test map 0.0956, against 0.0969 for the checkpoint they started from and 0.0976 for the 65-shot control. That is about 0.001–0.002, with one seed, so treat it as a hint.

**What did not work.**
- **Maps did not improve in the deterministic model itself.** The sigma cone is a cruder statistical model than many-shot Monte Carlo (test 0.1006 vs 0.0968), and nothing learned in training made up for it.
- **At 300 cases it memorised.** Training map error 0.054 against val 0.105 (`sigma_train_vs_val.json`). Part of the training-set fit carried over to Monte Carlo on the same cases (0.093 → 0.082); none carried over to new cases.
- **At 2,989 cases it no longer memorised (train 0.097, val 0.102) but the map error only moved from 0.105 to 0.102.** It is behind v2's Monte Carlo-trained ABC on maps (test 0.0974 vs 0.0939) with equal spectrum (0.0588 vs 0.0587), after about two thirds as many training samples. It was still improving when it stopped.
- **Technical-noise columns (my addition) made no difference on val or test.** Seed amplitude/phase jitter and pump timing/frequency/duration jitter each got a learnable level. All five grew during training (for example seed amplitude jitter from 2% to 6.8%), but the scores match the plain sigma cone.
- **A secant + Gaussian-closure readout of the sigma paths (my addition) was further from Monte Carlo than the plain unscented transform,** so I did not train it.

## What went wrong in the run

- **GPU memory contention.** From 12:13 to 12:40 two sigma jobs together needed more than 16 GB and both ran 3–6× slower. The technical-noise run got 911 steps instead of ~1,800.
- **A resume bug in my new training script** cost 7 minutes on the 2,989-case run (fixed).
- **Budgets are uneven** because of the above and a mid-run re-plan:
  - sigma cone: 60 min, 1,824 steps;
  - technical-noise variant: 60 min, 911 steps;
  - 65-shot control: 35 min, 1,251 steps;
  - 2,989-case run: 45 min, 1,236 steps.
- **The 2,989-case run was not in the brief.** I added it after seeing the memorisation, and shortened the optional control to make room.

## Next steps (in order)

1. **Stop trying to remove sampling noise; change what the model can represent.** Stage 0 says the map error is model error. The memorisation result says the branch can shape maps when given clean gradients. The gap is a model that does so in a way that generalises.
2. **Regularise the sigma-trained branch instead of adding data:** weight sharing across layers, a much smaller branch, or a stronger per-path DEL. The 300-case run shows the capacity is there; the 2,989-case run shows data alone is slow.
3. **Use sigma training as a pre-conditioner for Monte Carlo evaluation.** The one consistent gain was in the Monte Carlo scores of sigma-trained parameters. Alternate sigma steps (clean gradients) with many-shot validation, with 3 seeds, to see whether the 0.001–0.002 gain is real.
4. **Raise the number of sigma directions or switch later with a corrected mean.** 32 directions keep only 32–48% of the variance at 27.5 m. Either use r ≈ 96 (193 paths), or add the discarded variance back as a diagonal term.
5. **Run a longer 2,989-case sigma run with 3 seeds** before concluding anything about data scaling; this one was short and still improving.

## Files

**Results** (in `results_v3/`):
- `metrics_v3.md` / `.json`
- `test_results.json`
- `stage0_val.json`, `stage0_test.json`
- `unit_tests.json`
- `sigma_train_vs_val.json`
- plots: `shots_vs_rmse.png`, `lna_vs_mc.png`, `sigma_vs_shots.png`, `maps_val_v3.png` (example maps for 4 val cases)
- per-run folders `LNA/`, `SIGMA/`, `SIGMA_PLUS/`, `MC65/`, `SIGMA_3K/` with `log.txt`, `history.json`, `gradnorms.npy`, `final.json`, `predictions.npz`
- `checkpoints/`

**Code** (in `src/`):
- `statprop.py` (LNA, sigma points, fixed-reference DEL, technical-noise columns)
- `train_v3.py`
- `v3_stage0.py`
- `v3_tests.py`
- `v3_final.py`
- `v3_analyze.py`
