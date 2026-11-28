# v8 summary: why the physics maps were wrong, and what it would take to beat LLᵀ

Run 2026-11-15 18:28 → 20:47. All seven diagnostic steps were done, plus the follow-ups they led to.
Everything here uses the non-band measurement pool (test and band-set cases removed) and the 70 non-band val cases. **No test or band labels were read and nothing was scored on test or band.** Numbers below are val numbers.
Details: `results_v8/NOTES_v8.md` (live log with all tables), `ASSUMPTIONS.md` items 142–153.

## The answer in short

**Root cause.** The measured correlation maps are shaped mostly by the measurement, not by the fibre. Single-shot spectra were recorded by time stretch on an oscilloscope, and each shot's trace lands a fraction of a pixel to the left or right of the last one. A sideways shift changes every pixel in proportion to the local slope of the spectrum, so pixels on slopes of the same sign move together and pixels on opposite slopes move against each other. That alone, applied to the measured mean spectrum with one free number, reproduces the measured seed-specific map pattern at 0.47–0.50 correlation. LLᵀ, a full network, reaches 0.53. The physics network reached 0.17 because its detector had no such shift: it could only build seed-dependent correlations out of fibre noise, which gives a different pattern, so training kept them small.

**Can LLᵀ be beaten on maps from the seeds alone with 2,989 training cases?** Not yet. It is possible in principle: a perfect seeds → map model would reach a pattern correlation of about 0.78, LLᵀ is at 0.53. With the shift added to its detector the physics network improved more than from anything tried in v7 (val map skill −0.014 → +0.015, spectrum unchanged), but it is still far from LLᵀ (map 0.1005 vs 0.0862). What separates them now is named below.

**Everything else.** Spectrum accuracy is close to its floor already. Two acquisitions with identical seeds differ by 0.063 RMS in their mean spectra, so about 0.045 of any spectrum error is unpredictable from the seeds. The models are at 0.055–0.060.

## What the seven steps found

| step | question | result |
|---|---|---|
| 1 | How good could any seeds → map model be? | Same-seed, same-phase pairs share 0.61 of their seed-specific map variance → ceiling: pattern correlation 0.78, off-diagonal skill 0.6. LLᵀ 0.53 / 0.27. Three quarters of the repeatable structure is set by the seed phases. |
| 2 | Hidden seed delay or phase offset? | **No.** Model-to-data phase rotations sit at zero; no delay beats shuffled data. |
| 3 | Any seed-phase, delay or other input setting that fixes the pattern? | **No.** 190 settings (pump power, β2, β3, seed power, pulse durations, delays, linear and quadratic seed phase, phase offset and sign, chirp, detector resolution and noise, noise shape, wavelengths, 56 mixes of per-shot pump/seed noise). The best of all of them is the untouched BASE (0.15 at the 512 shots used for the scan); nothing at the reduced-noise reference exceeds 0.12. Letting every wavelength group pick its own phase offsets (cross-validated): 0.134 → 0.136. |
| 4 | Structure in the wrong place, or wrong sign? | **No.** Where the map responds to phase matches the data at 0.74–0.79, best shift 0 px, best stretch within 2.5% of 1. |
| 5 | Wrong phase combinations? | **No.** Same harmonics as the data ((1,0), (0,1), (1,−1) dominate), same phase convention; 10× too little power, and the pattern inside each harmonic is unrelated to the data (0.1–0.2; LLᵀ 0.7). |
| 6 | Is the plain physics better than the trained network? | **No.** With the learned corrections removed (calibration not refitted) the pattern correlation is 0.01 and the seed-specific spectrum is lost too (0.06). The learned branch and filters carry all of it. |
| 7 | Train with the cause fixed | See "Training with the shift in the detector". |

Steps 2–5 said the same thing from four sides: the model has structure in the right places, with the right phases, and the wrong content. `results_v8/harmonic_maps.png` shows it directly: the measured structure is smooth curved fringes along the diagonal, the physics gives a blocky cross pattern tied to single wavelengths.

## The mechanism, and the evidence for it

The paper's Methods describe the detection: time stretch of 420 ps/nm, a 5 GHz photodiode, a 6 GHz oscilloscope at 20 GSa/s, giving one sample every 0.12 nm (50 ps) and a real resolution of 0.48 nm. The paper also reports that the map is predicted twice as well from the measured mean spectrum (4.0%) as from the seeds (8.1%).

| test | result |
|---|---|
| One-parameter shift formula on the measured mean spectrum, 3,000 pool cases | pattern correlation **0.47–0.48** |
| Same on the 70 val cases | 0.455, map RMSE 0.0907 (train mean 0.1012, LLᵀ 0.0863) |
| LLᵀ trained with the shift term fed by the measured spectrum | map **0.0788** vs 0.0862 for plain LLᵀ; pattern correlation 0.63 |
| Shift added to the physics detector, no training | pattern correlation rises steadily with the shift: 0.169 → 0.201 at 1 px; map skill −0.030 → −0.008 |
| Physics network fine-tuned with a learnable shift (J) | learns 1.04 px; map skill +0.015 (was −0.014); pattern correlation 0.23 (was 0.20) |
| Two acquisitions with the same seeds | their mean spectra differ by a sideways offset of 0.9 px RMS; shift + level + stretch explain 46% of the difference |

The size is what unsynchronised sampling would give: the oscilloscope samples every 50 ps, so a pulse that is not locked to the sampling clock lands up to ±25 ps off (σ = 14 ps = 0.29 px). I cannot separate sampling jitter from a real shot-to-shot frequency shift with this data; both have the same signature. The paper does not mention either.

## Why the physics network is still behind LLᵀ

1. **The shift mechanism squares the spectrum's errors.** The map term is a product of two slopes. Feeding the formula a predicted spectrum instead of the measured one drops it from 0.455 to 0.28 (LLᵀ's spectrum) and 0.18 (the physics spectrum). The physics network's spectrum is as good as LLᵀ's on the wavelength-only part (match 0.95 for both) but its phase-dependent part has only 41% of the measured power and matches at 0.5–0.7 (LLᵀ 0.8). Slope correlation with the measurement: 0.62 physics, 0.74 LLᵀ, 0.81 ceiling.
2. **Part of the map belongs to the acquisition, not the seeds.** With a case's own spectrum the formula scores 0.50; with the spectrum of a same-seed partner measured at another time, 0.30. Each acquisition has its own trace offset (about 0.65 px) and power level. No seeds-only model can know them; this is what sets the 0.78 ceiling.
3. **Slow drift.** Same-seed spectra agree at 0.86 within 6 minutes and 0.57 a day or more apart; maps 0.68 and 0.43. The physics network follows drift with a spline of one knot per 3.6 hours.
4. **LLᵀ is limited by data, and the physics is not yet a substitute for data.** Trained on 10,000 and 40,000 cases instead of 3,000, plain LLᵀ reaches val map 0.0788 and 0.0733 (pattern correlation 0.63 and 0.69). The physics network would have to supply that fine structure from 2,989 cases, and its learned parts were frozen or shaped without the right measurement model.

## Training with the shift in the detector (step 7)

All from the v7 states, branch frozen, 3,000 steps, one seed, selected on val; 70 val cases at 1,024 shots.

| run | change | val spec | val map | map skill | pattern corr | spectrum slope match | learned shift |
|---|---|---|---|---|---|---|---|
| BASE | | 0.0604 | 0.1028 | −0.030 | 0.17 | 0.61 | |
| W (v7) | map loss ×4 | 0.0588 | 0.1019 | −0.014 | 0.20 | 0.64 | |
| **J** | W + learnable trace shift | 0.0591 | **0.1005** | **+0.015** | **0.23** | 0.62 | 1.04 px |
| JS | J + loss on the spectrum slope | **0.0582** | 0.1007 | +0.011 | 0.22 | 0.65 | 0.85 px |
| E (v7) | paper-level noise + line noise | 0.0652 | 0.1033 | −0.041 | 0.14 | 0.55 | |
| JE | E + learnable trace shift | 0.0641 | 0.1024 | −0.023 | 0.17 | 0.55 | 0.94 px |
| LLᵀ (2,989 cases) | | 0.0550 | 0.0862 | +0.275 | 0.53 | 0.74 | |

- The shift helps both starting points by a similar amount (+0.029 and +0.018 map skill), costs no spectrum, and the network settles on about one pixel each time.
- J is the first physics network with positive in-range map skill. The gain over W is 0.0014 in map RMSE: the largest from any single change to the physics since v5, and about a tenth of the distance to LLᵀ.
- The slope loss gives the best physics val spectrum (0.0582) and a slightly better slope match, with the same map as J. J and JS differ by less than run-to-run noise.
- With the broadband noise at the paper's level (JE) the maps stay worse than with the inflated noise (J).
- One seed per run; no test or band scoring.

## What to do to beat LLᵀ on maps without losing anything else

In order of how well the evidence supports them.

1. **Keep the trace shift in the detector model, everywhere.** It is the right measurement model, costs nothing in spectrum, and every later step depends on it. Shown: J.
2. **Retrain the learned branch with the shift in place.** The branch was trained in v5/v6 to imitate map structure it could not produce physically, and has been frozen since v7. It carries all of the seed-specific spectrum (step 6), including the phase-dependent part that is too weak. Unfreeze it from the J state with a spectrum-slope loss, selection on val, and early stopping against the memorising seen in v4. Not run here.
3. **Train on what the map depends on.** Add a loss on the slope of the mean spectrum, weighted toward the phase-dependent part. Run in part (JS): slope match 0.62 → 0.65 and the best physics val spectrum, map unchanged. With the branch frozen the loss has too little to work with; it belongs together with item 2.
4. **Use the paper's actual input.** Pump and seeds are flat-top filtered (74 and 37 GHz), so sinc-shaped pulses with sidelobes, and the input noise is ASE on the seed side only (1544.5–1557.5 nm). The model uses Gaussian pulses and a learned two-sided noise shape. This targets the phase-dependent part of the spectrum, where each seed interferes with the broadened pump. Untested; needs a retrain, not a scan, because the frozen network is tuned to Gaussians.
5. **Make the noise budget physical now that it can be.** With the shift doing the job the inflated broadband noise used to do, the 20–30 dB excess is no longer needed. Tested (JE): the shift helps the paper-level-noise model as much as the other, but that model stays behind J in maps (skill −0.023) and spectrum (0.0641). A physical noise budget is not a route to better maps by itself; revisit it after items 2–4.
6. **Train against shift-registered targets.** Each measured spectrum and map carries its acquisition's own offset. Estimating that offset per training case (a one-parameter registration against the model's prediction) and removing it gives cleaner targets. Evaluation stays on the raw data. Untested.
7. **Finer drift.** Replace the 16-coefficient pump-power drift spline with one that can follow hours, fitted on the training cases. Expected gain is modest: nearby training cases share little of the residual (correlation 0.02–0.22).

Two ways to win that change the rules, for completeness:

- **Measured spectrum as an input** (the paper's 4.0% task): the shift term alone turns LLᵀ's 0.0862 into 0.0788 on val, and the physics network could infer each case's trace offset and power from its measured spectrum. That is a different task from seeds → map.
- **More training cases:** the pool has 43,000 usable non-band cases. LLᵀ at 40,000 reaches 0.0733. Under the 2,989-case protocol this is not available; it does say that the remaining gap is fine structure that either data or better physics must supply.

**On keeping the rest:** nothing above trades spectrum for maps. J kept the spectrum (0.0591 vs 0.0588). Spectrum errors are within 0.010–0.015 of the 0.045 floor, and about 0.005 of what remains is the per-acquisition shift and level (fitting those per case takes the physics from 0.0591 to 0.0486 and LLᵀ from 0.0550 to 0.0432). The band-set spectrum advantage of the physics over LLᵀ was not re-measured in v8.

## What is not established

- That the shift is sampling jitter and not a physical frequency shift. Same signature in this data.
- That the fixes in the list above get the physics past LLᵀ. Only items 1, 3 (in part) and 5 were run; the rest are reasoned from the diagnostics.
- Test and band-set performance of anything new in v8 (J and the others). Not scored, deliberately.
- The plain-physics control (step 6) removed corrections without refitting the calibration. It shows the trained network depends on its learned parts, not that the NLSE cannot do better.

## Files

- `results_v8/`: `NOTES_v8.md`, `step1_ceiling.json`, `diag.json`, `scan.json`, `scan_jitter.json`, `jitter_test.json`, `llt_jitter.json`, `llt_scale.json`, `drift_pairs.json`, `spec_harmonics.json`, `val_table.json`.
- Figures: `evidence.png` (all models on one scale), `harmonic_maps.png`, `variance_budget.png`, `harmonic_match.png`, `phase_offsets.png`, `location_scan.png`, `fringe_sweep.png`.
- Code: `src/v8_common.py`, `v8_step1.py`, `v8_gpu1.py`, `v8_diag.py`, `v8_look.py`, `v8_scan.py`, `v8_scan2.py`, `v8_jitter.py`, `v8_jitter2.py`, `v8_jitter3.py`, `v8_spec.py`, `v8_spec_harm.py`, `v8_drift.py`, `v8_drift2.py`, `v8_pairdiff.py`, `v8_llt_jit.py`, `v8_llt_scale.py`, `v8_tables.py`; the detector shift is in `src/v7_common.py` (`MRModelV7._detect`), the new training arms (J, JE, JS) in `src/train_v7.py`. Runs J, JE, JS are stored under `results_v7/runs/` and `results_v7/checkpoints/`.
