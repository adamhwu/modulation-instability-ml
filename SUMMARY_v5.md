# v5 run: a multi-route, communicating DEL network trained from scratch

**Run window and outputs**
- **Window:** 2026-11-11 13:27 to 23:15 (hard stop 01:27 on 12 Nov). Test and band set were scored once, 22:38–23:08: 9 reference networks, 24 physics runs and the 45 single-route outputs inside the multi-route runs. Physics models use 1,024 shots.
- **Where things are:** live log in `results_v5/NOTES_v5.md`, choices in `ASSUMPTIONS.md` items 94–108, every table in `results_v5/metrics_v5.md`, figures in `results_v5/`.
- **Data:** 2,989 non-band training cases; selection on the 70 non-band val cases only; standard test set (200 cases, 55 of them band cases); bonus band set of 1,000 band cases never trained on. Band = either seed above 1555.55 nm.
- **Training:** every physics arm starts from nominal physics with all corrections at zero and runs 3,000 steps (256 shots, batch 4) with the v3 stability settings. One GPU job at a time.
- **Error format:** RMSE in the paper's units (spectrum / map). Square brackets are bootstrap 95% intervals over cases. Skill is against the mean of the model's own training set.
- **Everything in the brief ran:** four main arms with 3 seeds, two ablations with 2 seeds, all three spare items.

## Bottom line

1. **Three routes with communication (b2) train as reliably as one route and end level with it, a hair ahead in spectrum.**
   - Test: 0.0621 / 0.0956 against 0.0636 / 0.0961 for the single route (a). Band set: 0.0617 / 0.0890 against 0.0640 / 0.0898.
   - The spectrum gap (0.0015 on test, 0.0024 on the band set) is consistent across cases, but it is the size of the spread between seeds, so three seeds do not establish it. Maps are the same.
2. **Against the LLᵀ reference the answer depends on where you test.**
   - **On the band set the physics networks win on spectra:** 0.0617 (b2) and 0.0640 (a) against 0.0692. The reference's spectrum error grows 22% outside its training range; the physics networks' grows 2–5%.
   - **The reference wins on maps everywhere** (band set 0.0819 against 0.0890) and on spectra inside its training range. Every physics arm still has negative map skill.
3. **The routes do take different roles, the same ones on every seed.**
   - Only the coarsest route opens its gates, to the ceiling over the second half of the fibre.
   - The fine route carries the output where the seeds set it and hands a quarter of it to the other routes at 1564–1565 nm, where the light is mostly amplified noise.
4. **Three things failed.** Routes without communication (b1) failed on 2 of 3 seeds. One shared parameter set (d) failed on both seeds. Shot splitting (c) gave no gain.
5. **The design in the brief did not train as written.** The consistency penalty had to be given a direction (the finer route is always the teacher), and the input noise had to start at the v2 level. Both changes came from pilots and are listed below.

## Results on the test set and the band set

Seed means; "±" is the spread across seeds.

| model | seeds | test spectrum | test map | band spectrum | band map | band map skill |
|---|---|---|---|---|---|---|
| train-mean predictor | — | 0.0866 | 0.0940 | 0.0860 | 0.0880 | 0 |
| LLᵀ reference (k = 82, symmetry, no index) | 3 | 0.0597 ± 0.0005 | 0.0815 ± 0.0008 | 0.0692 ± 0.0011 | 0.0819 ± 0.0011 | +0.134 |
| LLᵀ + drift spline g(n) (spare item 3) | 3 | **0.0577** ± 0.0003 | **0.0812** ± 0.0006 | 0.0693 ± 0.0027 | **0.0817** ± 0.0017 | +0.137 |
| (a) single route, 77 layers | 3 | 0.0636 ± 0.0017 | 0.0961 ± 0.0005 | 0.0640 ± 0.0033 | 0.0898 ± 0.0006 | −0.041 |
| (b1) three routes | 3 | 0.0816 ± 0.0156 | 0.0980 ± 0.0014 | 0.0817 ± 0.0178 | 0.0919 ± 0.0024 | −0.091 |
| (b2) three routes + gates | 3 | 0.0621 ± 0.0026 | 0.0956 ± 0.0007 | **0.0617** ± 0.0011 | 0.0890 ± 0.0007 | −0.023 |
| (c) shot splitting on (a) | 3 | 0.0726 ± 0.0170 | 0.0977 ± 0.0015 | 0.0722 ± 0.0198 | 0.0909 ± 0.0024 | −0.068 |
| (d) b2 with shared parameters | 2 | 0.0905 ± 0.0022 | 0.1102 ± 0.0002 | 0.0903 ± 0.0026 | 0.1049 ± 0.0004 | −0.423 |
| (e) b2 without learned Lagrangians | 2 | 0.0636 ± 0.0023 | 0.0957 ± 0.0007 | 0.0641 ± 0.0003 | 0.0895 ± 0.0005 | −0.034 |

Bold marks the best value in each column. All predicted maps are valid correlation matrices (100% for every model). VRMSE, skill on test and the intervals for every row are in `metrics_v5.md`.

**Paired differences** (same resampled cases; negative means the first model is better):

| comparison | set | Δ spectrum [95%] | Δ map [95%] |
|---|---|---|---|
| (b2) − (a) | test | −0.0015 [−0.0023, −0.0008] | −0.0006 [−0.0008, −0.0004] |
| (b2) − (a) | band | −0.0024 [−0.0028, −0.0021] | −0.0008 [−0.0009, −0.0007] |
| (b2) − LLᵀ | test | +0.0024 [−0.0002, +0.0049] | +0.0140 [+0.0124, +0.0158] |
| (b2) − LLᵀ | band | **−0.0075 [−0.0088, −0.0062]** | +0.0071 [+0.0065, +0.0077] |
| (a) − LLᵀ | test | +0.0040 [+0.0013, +0.0066] | +0.0146 [+0.0128, +0.0163] |
| (a) − LLᵀ | band | **−0.0051 [−0.0064, −0.0037]** | +0.0079 [+0.0073, +0.0085] |
| (b2) − LLᵀ with drift | band | −0.0076 [−0.0091, −0.0061] | +0.0072 [+0.0066, +0.0079] |
| (e) − (b2) | test | +0.0015 [+0.0006, +0.0024] | +0.0002 [−0.0000, +0.0004] |
| (e) − (a) | test | −0.0001 [−0.0009, +0.0009] | −0.0004 [−0.0006, −0.0002] |

- **How to read the intervals.** They resample cases with the seed-averaged error per case. They say the gap is consistent across cases for these trained networks. They do not cover seed-to-seed variation, which is ±0.002–0.003 in spectrum.
- **Inside and outside the training range.** On the 145 non-band test cases: LLᵀ 0.0565 / 0.0815, (a) 0.0612 / 0.0976, (b2) 0.0603 / 0.0972. On the 1,000 band cases: 0.0692 / 0.0819, 0.0640 / 0.0898, 0.0617 / 0.0890. The reference's maps do not degrade at all outside the range; its spectra do.
- **The 55 band cases inside the test set do not separate the models** (LLᵀ 0.0673, (b2) 0.0665, (a) 0.0697 in spectrum). The physics advantage shows on the 1,000-case band set, which is the larger sample.
- **The drift model changes nothing in the comparison.** The physics arms use the case index through smooth drift splines, so the like-for-like reference is LLᵀ with a drift spline. It gains 0.002 in spectrum on test and nothing on the band set.

## What the three-route network learned (b2; the same pattern on all 3 seeds)

- **Only the coarsest route listens.** R3's gates sit at the 0.5 ceiling at 38 m and from 173 m to 350 m, and at 0.2–0.45 in between. R1's and R2's gates stay below 0.03. Nothing rewards a finer route for listening, and the data loss does not ask for it.
- **Communication halves the mismatch between routes.** R1–R3 mismatch at the fibre end is 0.92 with gates and 1.85 without (b1 seed 0; 2 means unrelated fields). Over the first 135 m it stays below 0.15 with gates.
- **The gates are bought by the consistency penalty** (spare item 2, one seed each):

  | κ | test spectrum / map | R3 gate, mean over z | R1–R3 mismatch at the fibre end |
  |---|---|---|---|
  | 0.01 | 0.0636 / 0.0964 | 0.09 | 1.27 |
  | 0.1 (main arm, same seed) | 0.0650 / 0.0963 | 0.39 | 0.92 |
  | 1 | 0.0688 / 0.0977 | 0.45 | 0.80 |

  Accuracy barely moves over two orders of magnitude in κ; κ = 1 is 0.004 worse in spectrum.
- **Where the weights went.** R1 holds 0.92–0.97 of the output from the pump out to 1562.5 nm, 0.75–0.78 at 1564–1565 nm, and 0.93 at the red edge. R2 takes 0.14–0.19 at 1564–1565 nm; R3 takes 0.06–0.07.
  - The idlers of the seeds fall at 1557.3–1562.3 nm. So the fine route works alone where the seeds set the output, and the mix is used just beyond, where the light is mostly amplified noise.
  - This is the reverse of "coarse for the expected part". The coarse routes get weight where only the statistics matter and the individual shot does not. That reading is mine; the weights are the measurement.
- **The mix adds about 0.002 in spectrum over the network's own fine route.** Each route alone through the detector, on test: R1 0.0641 / 0.0960, R2 0.115 / 0.107, R3 0.138 / 0.103; combined 0.0621 / 0.0956. The same comparison on the band set gives 0.0028.
- **A synchronised coarse route is worth less in the mix.** R3's weight at 1564–1565 nm is 0.06–0.07 with gates and 0.18–0.24 without them (b1 seed 0).
- **Effective Lagrangians.** Kerr terms δ are +0.025, −0.004 and +0.125 for R1, R2, R3. They cut R2's DEL residual from 0.10 to 0.002 and R3's from 0.118 to 0.080. R1's residual (0.054) comes from its learned branch, which a Lagrangian of this form cannot absorb.
- **All routes stay chaotic** (chaos score 3.2, 2.5, 2.3; the single route has 3.2). That is why they cannot agree shot by shot unless they communicate.

Figures: `routes_weights.png`, `gates_vs_z.png`, `consistency_vs_z.png`, `del_per_route.png`.

## Arm by arm

**(a) Single route.** 3 of 3 seeds trained normally: gradient norm median 5.7, no step above 1e3, γP0 within 0.2% of the reference. The best state is the last or next-to-last check on every seed, so 3,000 steps from scratch is not converged. 0.29 s per step, 4.5 GB.

**(b1) Three independent routes: fragile.**
- Seed 0 trained normally (test 0.0636 / 0.0966).
- Seed 1 went unstable: gradient norm median 1,584, 59% of steps above 1e3, the fine route's chaos score 8.7. Test 0.0886 / 0.0981.
- Seed 2 stayed calm but settled in a poor solution: the medium route took over the far half of the spectrum, the seed level fell 8 dB and the input noise rose 6 dB. Test 0.0924 / 0.0993.
- **Why.** Adding decorrelated fields loses power in the noise-driven part of the spectrum, so the network must make it up with scale, gain or noise, and two of those are bad choices. With open gates the coarse route follows the fine one and the problem does not arise.
- **Extra `b1x`** (seed 2 again, plus a data loss on the fine route alone): trains normally, test 0.0652 / 0.0960. But the fine route's weight goes to 0.97–1.00, so the network stops mixing. Anchoring the fine route removes the failure and the mix together.

**(b2) Three routes + gates.** 3 of 3 seeds trained normally (gradient norm median 5.9, no step above 1e3). 0.41 s per step, 11.4 GB. Results above.

**(c) Shot splitting.**
- The surprise rule put the splits at 5 m and 365 m. The step-doubling profile of the trained (a) network is low over the first third (0.7–3.3 ×10⁻³), jumps exactly where the learned branch starts (135 m), and is a plateau of 6–12 after that; the first layer pair is a spike of its own. On a trained network this measure tracks where the learned parts sit, not where the physics is hardest.
- Two seeds match (a) in spectrum and are slightly worse in map (test 0.0620–0.0635 / 0.0967–0.0970). One seed settled in the weak-seed solution (0.0922 / 0.0995).
- **The network uses the kick as a noise source.** On the two good seeds it raised the 5 m kick from −40 dB to about −15 dB relative to the field and left the 365 m kick alone.
- **Extra `c2`** (splits at 135 m and 255 m, 1 seed): both kicks raised (−16 and −21 dB), test 0.0642 / 0.0973. Moving the splits off the fibre ends does not help.

**(d) Shared parameters: fails.** Both seeds unstable from the first trained steps (82% of steps above 1e3, γP0 up to 57.5 /km, effective Lagrangians running away). Test 0.0905 / 0.1102, worse than the mean predictor on maps. Routes need their own parameters: with one set, correcting the coarse route moves the fine route it is being corrected towards.

**(e) No learned Lagrangians: no loss.** Test 0.0636 / 0.0957, level with (a) and 0.0015 behind (b2) in spectrum. Without ΔL, R2 still reaches a DEL residual of 0.002: it bends its own dispersion and Kerr corrections to fit the plain midpoint law instead of bending the law. Accuracy does not depend on which.

## Spare items

**1. 300 training cases** (2 seeds each; LLᵀ at 300 cases added by me, 3 seeds):

| model | test spectrum / map | band spectrum / map |
|---|---|---|
| (a) | 0.0721 / 0.0979 | 0.0740 / 0.0918 |
| (b2) | 0.0777 / 0.0983 | 0.0806 / 0.0926 |
| LLᵀ | 0.0738 / 0.0925 | 0.0769 / 0.0890 |

- The single route loses 0.009 in spectrum with 10× less data. LLᵀ loses 0.014.
- At 300 cases the single route matches LLᵀ on test spectra (difference −0.0016 [−0.0046, +0.0011]) and beats it on the band set (−0.0029 [−0.0043, −0.0015]). LLᵀ keeps the better maps.
- (b2) is 0.006 worse than (a) in spectrum at 300 cases; one of its two seeds accounts for it.

**2. κ sweep:** in the section above.

**3. LLᵀ drift model:** in the results table. Non-band val 0.0521 / 0.0843 against 0.0562 / 0.0861 without the index.

## Stability

| arm | runs that trained normally | what went wrong |
|---|---|---|
| (a) | 3 of 3 (and 2 of 2 at 300 cases) | — |
| (b1) | 1 of 3 | one unstable, one weak-seed solution |
| (b2) | 3 of 3 (and 2 of 2 at 300 cases, 2 of 2 in the κ sweep) | — |
| (c) | 2 of 3 (and `c2` 1 of 1) | one weak-seed solution |
| (d) | 0 of 2 | unstable |
| (e) | 2 of 2 | — |
| (a) from −60 dB flat noise | 0 of 1 (stopped at step 1,400) | γP0 drifted 19% above the reference, gradient norm 5.5e5 |

## Where I departed from the brief, and why

1. **Input noise starts at −37.4 dB with the v1 spectral shape (what v2 started from), not at −60 dB flat.** The first (a) run from −60 dB showed the v2 blow-up signature and was stopped. I read "its v2 initial values" this way afterwards; if you meant the config's −60 dB, that reading does not train.
2. **The finer route is always the teacher.**
   - With gradients flowing everywhere, the consistency penalty was lowered by weakening the physics for every route: in 300 steps the seed level fell from −25 to −32 dB and γP0 by 6.5%.
   - With R1 protected but the R2–R3 pair symmetric, R2 and R3 agreed with each other by both going quiet (mutual mismatch 0.006, chaos 0.4–0.5, own spectrum error 0.175).
   - So in both pairs the finer route is a constant target, and coarser routes read the shared calibration, the input field and finer routes' gate signals as constants. The penalty values are the brief's; only where their gradients go differs.
   - A side effect: the shared calibration is trained through the fine route only.
3. **"Relative to field power" is taken per frequency bin.** Relative to total power, the pump bins would be the whole penalty.
4. **Sync points fall inside R1 and R2 layers** (77 and 39 layers do not share boundaries with 20). Those layers are taken in two parts; the layer counts and parameters are unchanged.
5. **The physics arms keep the codebase's drift model.** The reference has no index, as asked; the drift reference gives the like-for-like comparison.
6. **γP0 starts at the v3 reference (49.99 /km).** It and the starting noise were calibrated in v2 on the standard 300 cases, 92 of which are band cases. Both are properties of the setup, not of the seeds.
7. **(c) and (b1)/(b2) swapped places in the queue,** and the cheap drift reference ran before the κ sweep. Everything still ran.
8. **Speed only:** no gradient checkpointing, and the three routes run as stacked joint steps (1.19 s per step down to 0.41). Checked equal to the plain loop to float precision (`src/v5_tests.py`).

## Not run

- `b2m` (consistency on the shot-mean field only) and the second seed of `b1x`: my own extras, dropped for time.
- The flat-noise (a) run was stopped, not finished.

## Next steps

1. **Use each model where it wins.** Spectra from the physics network and maps from LLᵀ gives 0.0617 / 0.0819 on the band set today, with no new training. A network that takes the physics spectrum as an input to the LLᵀ map head is the natural next model.
2. **Train longer before judging the 0.002 gap.** Almost every physics run was still improving at step 3,000. Rerun (a) and (b2) at 3–4× the steps, 3 seeds, and see whether the gap grows or closes.
3. **Give the noise-near-the-lines source a proper test.** In 3 of 4 splitting runs the network raised a kick proportional to the field to about −15 dB. That is a noise source riding on the pump and seeds, which the model otherwise lacks. Add it to the single route without any splitting.
4. **Make the mix power-preserving.** Combine at the level of statistics, or normalise the weights so decorrelated routes do not lose noise power. That removes the pressure that broke (b1).
5. **Measure surprise with the routes themselves.** The mismatch between an untrained fine and coarse route rises from 0.003 at 19 m to 1.0 by 190 m. It needs no trained network and points at the physics, which step doubling of a trained network did not.
6. **A z-dependent effective Lagrangian for the coarse route.** A constant one absorbs R2's residual almost completely and R3's only by a third.

## Files

- `SUMMARY_v5.md` (this file), `ASSUMPTIONS.md` items 94–108.
- `results_v5/NOTES_v5.md`: live log, including the three pilots.
- `results_v5/metrics_v5.md` and `.json`: every table, with intervals and all paired differences.
- `results_v5/final/`: the single scoring pass (`results_final.json`, per-case statistics, test predictions).
- Figures in `results_v5/`: `routes_weights.png`, `gates_vs_z.png`, `consistency_vs_z.png`, `del_per_route.png`, `splitting.png`, `example_maps_v5.png`, `training_curves_v5.png`.
- Code: `src/train_v5.py` (all physics arms), `src/v5_common.py`, `src/v5_ref.py`, `src/v5_surprise.py`, `src/v5_final.py`, `src/v5_analyze.py`, `src/v5_tests.py`, `src/v5_runner.py`.
