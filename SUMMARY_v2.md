# v2 run: axis fix, error bars, learning curve, DEL experiment

**Run window and outputs:**
- **Window:** 2026-11-09 21:41 → 2026-11-10 05:40. The laptop went into standby from 22:27 to 00:16, so about 6 h of GPU time was used.
- **Where things are:** live reasoning in `results_v2/NOTES_v2.md`, choices in `ASSUMPTIONS.md` items 38–49, all outputs in `results_v2/`.
- **Error format:** all errors are RMSE on the [0,1] scales; "± x" is the sample std over training seeds.
- **Test set:** scored exactly once, at 04:51–04:55, after all training had finished.

## Bottom line

1. **The DFT wavelength axis is off by +0.8 nm** (true = labelled + 0.8). Three independent checks agree, and fixing it is now part of the model. It changes B and ABC only slightly and A not at all.
2. **With error bars, the combined model ABC is the best and most reliable physics model at 300 cases.**
   - **Test:** spectrum + map 0.1656 ± 0.0013, against 0.1690 ± 0.0017 for the paper-style MLP. ABC wins on spectrum (0.068 vs 0.077); the MLP wins on maps (0.092 vs 0.097).
   - **B is as good when it trains, but 1 of 3 seeds failed.**
3. **Learning curve:** the physics advantage is real for spectra and shrinks with data. It never appears for maps.
   - **Spectra:** ABC at 300 cases matches an MLP trained on roughly 1,000–1,400 cases. At 2,989 cases ABC still leads on spectrum (test 0.0587 vs 0.0639).
   - **Maps:** the MLP is better at both sizes, and the gap grows with data (test 0.094 vs 0.082 at 2,989).
   - **Against the paper:** neither model reaches the paper's accuracy with 5% of its data.
4. **The DEL result needed correcting; the corrected version is stronger.** v1's "10 vs 10⁸" was one seed. Over 19 runs:
   - **Mechanism:** gradient explosions happen when the *learned network itself* becomes more chaotic than the fibre. Across the 16 C-type runs, perturbation growth through the trained network ranks with the median training gradient norm at ρ = 0.95.
   - **Two routes lead there:** spurious gain in the free layers, and the physics calibration (γP0) drifting toward more MI gain.
   - **What each fix controls:**
     - DEL largely controls the first route (one of three λ = 0.1 seeds still had 18% unstable steps late in training) and gives the best accuracy.
     - Freezing γP0 controls the second.
     - DEL with γP0 frozen was fully stable. That is one run, but it is the same seed that blew up with γP0 free.
     - Generic L2 does neither.
     - All-pass (energy-conserving) filters are reliably stable but no more accurate than no penalty.

## 1. The wavelength axis

| evidence | implied offset δ (true = labelled + δ) |
|---|---|
| Seed→idler alignment: correlation of the seed-dependent spectrum with FWM idler positions (2ω_p − ω_s), 59,700 non-val/test cases | **+0.80 nm** (corr 0.060 vs 0.023 at δ = 0; bootstrap 90% interval [0.80, 0.80] on a 0.05 nm grid) |
| Measured short-wavelength filter edge (half-max at labelled 1556.17 nm) vs the paper's stated DFT window start, 1557 nm | +0.83 nm |
| Paper Fig. 4: the DFT passband starts at the pump's red foot, so the pump should sit at the window edge | consistent with +0.8; δ = 0 would put the pump 6 pixels inside the window |
| v1 A's free learned shift | +0.53 nm (same direction, partway) |

- **v1 sign error.** v1's SUMMARY gave this offset as "−0.85 nm, the opposite of A's +0.53". That was a sign-convention error, now corrected in `SUMMARY.md` and `results/NOTES.md`.
- **Orientation is fine.** The stored axis is descending but consistent with the data; there is no flip. The paper's Fig. 5a plots the same uncorrected labels.
- **The fix in the model.** The detector shift is now frozen at +0.8 nm. A learnable waveshaper long-pass edge acts on the optical spectrum before the 0.48 nm blur. It converged to a true 1557.02–1557.07 nm, the paper's stated window start.
- **Effect on A:** none (val sum 0.1935 → 0.1921; test 0.1912 → 0.1905). A stays in a noise-dominated regime whose predictions barely depend on the seeds.
- **Effect on B and ABC:** small spectrum gains (good B seeds: val spectrum 0.0692 vs v1 0.0708). The ABC comparison is confounded, because v2 ABC starts from A rather than from a trained B. `axis_fix.png` shows the evidence.

## 2. Main results at 300 cases, with error bars

| model | seeds | val spectrum | val map | **test spectrum** | **test map** | **test sum** |
|---|---|---|---|---|---|---|
| predict training mean (v1) | — | 0.0846 | 0.0988 | 0.0858 | 0.0939 | 0.1797 |
| A, axis fixed | 1 | 0.0858 | 0.1063 | 0.0884 | 0.1022 | 0.1905 |
| B, axis fixed | 3 | 0.0725 ± 0.0057 | 0.1018 ± 0.0013 | 0.0726 ± 0.0058 | 0.0975 ± 0.0014 | 0.1701 ± 0.0072 |
| **ABC, axis fixed** (A + B branch + free filters + DEL λ = 0.1) | 3 | **0.0698 ± 0.0005** | 0.1017 ± 0.0002 | **0.0682 ± 0.0014** | 0.0973 ± 0.0001 | **0.1656 ± 0.0013** |
| MLP (paper-style) | 3 | 0.0799 ± 0.0010 | **0.0965 ± 0.0002** | 0.0767 ± 0.0019 | **0.0923 ± 0.0003** | 0.1690 ± 0.0017 |

- **ABC beats the MLP on test** by 0.0034 in the sum, about 1.6 combined standard deviations. It wins clearly on spectrum and loses on maps. On val the ordering is the same (0.1716 vs 0.1763).
- **B is bimodal.** Seeds 0 and 1 give test sums 0.1671 and 0.1648, as good as ABC. Seed 2 failed to train (0.1783): its calibration drifted to γP0 = 56 /km and noise −34.5 dB, and its gradients exploded. This is the same chaos mechanism as in §4. ABC's three seeds agree to within 0.0024.
- **Every B and ABC run was still improving at its last step.** The step budgets were short, so these are not converged numbers.
- **At 300 cases, no physics model beats the MLP on maps,** or the mean-predictor map on test (0.0939).

## 3. Learning curve (data efficiency)

| training cases | ABC spectrum (val / test) | MLP spectrum (val / test) | ABC map (val / test) | MLP map (val / test) |
|---|---|---|---|---|
| 300 | 0.0698 / 0.0682 (3 seeds) | 0.0799 / 0.0767 | 0.1017 / 0.0973 | 0.0965 / 0.0923 |
| 2,989 | **0.0584 / 0.0587** (1 seed) | 0.0601 / 0.0639 | 0.0987 / 0.0939 | **0.0863 / 0.0816** |
| 19,896 (v1 MLP, 1 seed, short CPU run) | — | 0.0491 / 0.0517 | — | 0.0735 / 0.0712 |
| paper, ~57,000 (different val set) | — | 4.1% | — | 8.1% |

- **Spectrum: the physics prior is worth about 3–5× data at 300 cases** (log-linear interpolation of the MLP curve: ABC's 300-case error ≈ an MLP at ~1,000 [val] to ~1,400 [test] cases). At 2,989 cases it is worth about 1.3× [val] to 2× [test].
- **The 2,989-case ABC run hadn't converged.** Train ≈ val throughout, and val was still falling at the last step. One seed only.
- **Maps: no data-efficiency gain.** The MLP is better at both sizes and the gap widens with data. The physics model's map error barely moves from 300 to 2,989 cases (test 0.097 → 0.094), so the map limit is the model class (noise model, Kerr-only physics), not data.
- **The paper's target was not met.** "Paper accuracy with 5–10% of the data" would need test RMSE ≈ 4.1% / 8.1% at ~3,000–6,000 cases. ABC gets 5.9% / 9.4%, the MLP 6.4% / 8.2%. The val sets differ, but the gap is too large to be a val-set artefact.
- **Plot:** `results_v2/learning_curve.png`.

## 4. DEL experiment: what keeps an unrolled physics network trainable?

**Design.**
- **Model:** variant C (free per-layer complex filters plus a per-layer Kerr scale on the NLSE split-step network).
- **Shared setup:** same base state and fixed axis, 2,500 steps, 300 cases.
- **Seeds:** 3 per condition, except L2, which has 2 because its third seed was cut at the deadline.
- **Instability measure:** the share of steps whose pre-clip gradient norm exceeds 1e3.
- **Chaos measure:** log growth of a 1e-4 in-band input perturbation through the 154 trained layers. The physical fibre model gives 4.9.

| condition | runs | runs blown up (>50% of steps > 1e3) | % steps > 1e3 per seed | perturbation growth per seed | best val sum | test sum |
|---|---|---|---|---|---|---|
| no penalty | 3 | 2 | 89, 0.6, 91 | 10.2, 5.7, 9.2 | 0.1922 ± 0.0007 | 0.1907 ± 0.0029 |
| L2 on the filters (generic regulariser) | 2 | 1 | 33, 92 | 9.4, 10.0 | 0.1925 ± 0.0009 | 0.1923 ± 0.0027 |
| **DEL, λ = 0.1** | 3 | **0** | 18, 0, 0.2 | 8.4, 3.8, 4.4 | **0.1900 ± 0.0027** | **0.1872 ± 0.0058** |
| DEL, λ = 1 | 3 | 1 | 3.7, 68, 0 | 3.9, 10.2, 3.3 | **0.1899 ± 0.0019** | **0.1867 ± 0.0050** |
| all-pass filters (energy-conserving by construction) | 3 | 0 | 0, 0.04, 0.8 | 4.5, 6.1, 4.8 | 0.1917 ± 0.0007 | 0.1900 ± 0.0018 |
| *causal test:* no penalty, γP0 frozen (seed 0) | 1 | — | 48 (vs 89 with γP0 free) | 9.2 (vs 10.2) | 0.1911 | 0.1900 |
| *causal test:* DEL λ = 1, γP0 frozen (seed 1) | 1 | — | **0 (vs 68 with γP0 free)** | **4.6 (vs 10.2)** | 0.1919 | 0.1895 |

**What this shows.**
- **Chaos in the learned network predicts exploding gradients.**
  - Across the 16 C-type runs, the rank correlation between the trained network's perturbation growth and its median training gradient norm is **0.95**. Across all 24 models, including A, B, ABC and the learning-curve run, it is 0.71.
  - Gradient norms at *fixed* parameters correlate the same way (0.74). So the loss landscape itself is rough, not just the optimiser trajectory.
  - This matches known results on training networks through chaotic dynamics. Plot: `chaos_vs_gradients.png`.
- **There are two separate routes into chaos.**
  - **Spurious gain in the free layers.** All three no-penalty blow-ups show it. Freezing γP0 halves the problem but does not remove it (48% of steps still above 1e3).
  - **The calibration drifting into a higher-MI-gain regime.** Both runs that blew up *despite* a penalty (L2 seed 1, DEL λ = 1 seed 1) had γP0 rising from ~49 to 53–60 /km. So did the failed B seed. The DEL-penalised runs that stayed stable ended at γP0 ≤ 48. The all-pass runs stayed stable even when γP0 reached 52–54, consistent with all-pass removing the filter-gain route.
  - The DEL penalty cannot see the second route, because its Hamiltonian uses the model's own γP0. Freezing γP0 on the DEL λ = 1 seed that blew up made it fully stable (0% vs 68% of steps above 1e3; growth 4.6 vs 10.2).
- **What each constraint buys.**
  - **DEL** (either λ) gives the best accuracy and the most seed-dependent predictions: case-to-case spread 0.014–0.015, against 0.008–0.010 for the others. At λ = 0.1 none of its three seeds blew up. At λ = 1 one did, through the γP0 route.
  - **All-pass filters** are the most reliably stable but no more accurate than no penalty.
  - **L2** is as unreliable as no penalty.
- **Revised claim** (vs v1's "DEL keeps training stable"). A variational penalty keeps an unrolled physics network trainable *to the extent that it stops the learned layers from creating spurious amplification*. It improves accuracy while doing so. It does not protect against chaos entered through the physical parameters themselves. Those need their own bound, or the penalty's Hamiltonian must use a reference γP0 rather than the learned one.
- **Caveats.**
  - 2–3 seeds per condition, at 300 cases, on one dataset.
  - The causal tests are one run each.
  - The accuracy differences between DEL and the others (~0.002–0.004 on val) are about 1 std.
  - The stability differences are the robust part.
- **Plots:** `del_summary.png` (per-seed overview), `del_experiment.png` (traces), `chaos_vs_gradients.png`.

## 5. What went wrong or was not done

- **Lost 1 h 48 min to standby** (22:27–00:16). The active "Turbo" power plan sleeps after 5 min idle on AC. A helper (`src/keepawake.py`) now holds a Windows power request during runs; your power settings are unchanged. I re-planned after the standby.
- **Added during the run** (pre-registered in the orchestrator before their results): DEL λ = 1 (3 seeds) and the two γP0-frozen causal tests.
- **Skipped:** L2 seed 2, cut at the deadline. L2 had already failed on both earlier seeds.
- **Not attempted:** the extrapolation baseline (held-out band of seed wavelengths). There wasn't time after the standby.
- **Single seed for the 2,989-case physics point.** Short step budgets everywhere: every B and ABC run was still improving at its last step.
- **The ABC protocol changed from v1.** It now starts from A rather than from a trained B. That makes B vs ABC a fair comparison, but v1-vs-v2 ABC is not a pure axis comparison.

## 6. Next steps (in order)

1. **Bound or reference γP0 in the DEL Hamiltonian.** Compute the penalty with a fixed reference γP0, or put a tight prior on γP0 drift. The causal test says this closes the remaining instability route. Then rerun ABC and B with it: B's failed seed is the same failure.
2. **Train ABC longer at 2,989 cases with 3 seeds.** It was still improving, and this is the cheapest way to firm up the data-efficiency number.
3. **Attack the map error through the noise model,** not more data. The physics map error is flat from 300 to 2,989 cases. Candidates: temporally structured pump noise (finite-bandwidth ASE), seed amplitude and phase jitter, pump chirp.
4. **Run the extrapolation test:** hold out seeds in, say, 1553.5–1554.5 nm, with ABC vs the MLP.
5. **For the "method that transfers" claim,** test whether a direct penalty on the network's finite-time Lyapunov growth (cheap; `src/lyapunov.py` already computes it) works as well as DEL without needing the Hamiltonian.

## Files

**Results** (in `results_v2/`):
- `metrics_v2.md` / `.json`
- `test_results.json`
- `del_experiment.md` / `.json`
- `lyapunov.json`
- `chaos_vs_gradients.json`
- `learning_curve.json`
- `axis_check.json`
- plots: `axis_fix.png`, `learning_curve.png`, `del_summary.png`, `del_experiment.png`, `chaos_vs_gradients.png`
- per-run folders with `log.txt`, `history.json`, `gradnorms.npy`, `learned_params.json`, `predictions.npz`
- `checkpoints/`

**Code** (in `src/`):
- `run_v2.py` (orchestrator)
- `train.py` (step budgets, test lock)
- `physics.py` (axis, edge filter, all-pass and L2 controls, γP0 freeze)
- `final_eval.py`
- `analyze_v2.py`, `del_summary_plot.py`
- `lyapunov.py`
- `axis_check.py`
- `keepawake.py`

The v1 code is backed up in `src_v1_backup/`.
