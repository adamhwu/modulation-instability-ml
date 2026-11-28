# v7 summary: seed-specific map structure for the physics model

Run 2026-11-15 12:06 → 18:06 (6 h, hard stop). BASE = v6 pooled-shots physics network, seed 0, learned branch frozen in every training run. Train 2,989 non-band cases, selection on the 70 non-band val cases only, test (200) and band set (1,000) scored once at the end.
Details: `results_v7/NOTES_v7.md` (live log), `results_v7/metrics_v7.md` (all tables), `ASSUMPTIONS.md` items 122–141.

## Result in one paragraph

None of the stages gave the physics model correct seed-specific map structure. The run did find out why. The physics can produce structure of the measured size: lowering the input noise by 10 dB gives the data's phase sensitivity and idler flip amplitude with no training. But that structure is in the wrong pattern. The seed-specific part of the physics maps correlates only 0.17–0.20 with the measured one (LLᵀ: 0.53), and the extra structure that lower noise brings out correlates even less (0.10 at −10 dB, 0.05 at −20 dB). With a pattern that poor, small flat structure is the error-minimising answer, and every training arm returns to it by whichever route is left open (more noise, less seed power, or pump amplitude noise). Flat maps are a symptom of wrong pattern, not of a weak loss or a mis-set input.

## S1: input conditions (no training)

**Phase-flip diagnostic** (30 groups of 40 training-pool cases with both seeds within 0.1 nm; `phase_flip_fit.png`):
- Data: the correlation at the idler-pair pixel follows a + b·cos(Δφ − c) with median b = 0.120 (0.22–0.32 in the strongest groups), but Δφ explains only ~10% of that pixel's variance.
- BASE: median b = 0.029, a quarter of the data's (ratio 0.24).
- Location: the pixel with the strongest phase dependence is a median 17 px (data) and 20 px (BASE) from the idler-pair pixel, so the idler pair is not where the phase dependence is strongest in either.
- Phase shift: −0.84 rad on average but inconsistent between groups (consistency 0.19 of 1). No seed–pump phase offset can be read from it.

**Scan** (28 single-factor settings + a 5×5 grid over pump wavelength × phase offset; `scan_results.png`): the trained BASE sits at a sharp optimum at the nominal inputs. Pump wavelength, delay and phase offset all make it worse when moved; chirp and duration barely matter. No setting changes the seed-structure metrics (case-to-case std 0.025–0.034 vs 0.075; phase sensitivity 0.026–0.033 vs 0.072).

**Decision:** best candidate (positive chirp) gains +0.0016 val map skill on 70 cases at 1,024 shots, below the 0.01 threshold. **Nominal inputs kept.** The "S1 input condition alone" is therefore the BASE itself.

## S1b (added): can the frozen physics reach the data's structure at all?

Global offsets on the frozen BASE, 70 val cases, 1,024 shots (`capacity_scan.png`):

| input noise | spec RMSE | map RMSE | case-to-case std (target 0.075) | phase sens. (data 0.072) | flip ratio | size of seed-specific part vs data | pattern correlation with data |
|---|---|---|---|---|---|---|---|
| as calibrated | 0.0604 | 0.1028 | 0.026 | 0.028 | 0.37 | 0.29 | +0.17 |
| −10 dB | 0.0782 | 0.1142 | 0.055 | 0.076 | 0.97 | 0.57 | +0.10 |
| −20 dB | 0.0929 | 0.1400 | 0.095 | 0.138 | 1.99 | 0.97 | +0.05 |

Raising the seed power instead (+3 to +10 dB) leaves the structure where it is (case std 0.025–0.029) and costs spectrum. The input noise level is what sets the amount of seed structure; 10 dB less gives the measured amount, the paper's level (20–30 dB less) gives about twice too much.

## S2: anti-flattening objectives (3,000 steps each, val: 70 cases, 1,024 shots)

| arm | spec RMSE | map RMSE | map skill | case-to-case std | phase sens. | flip ratio | what happened |
|---|---|---|---|---|---|---|---|
| BASE | 0.0604 | 0.1028 | −0.0301 | 0.026 | 0.028 | 0.37 | |
| A control | 0.0590 | 0.1025 | −0.0255 | 0.027 | 0.030 | 0.41 | seed level drifts down 2 dB |
| W map loss ×4 (added) | 0.0588 | 0.1019 | −0.0138 | 0.028 | 0.028 | 0.37 | no spectrum cost, stable, no seed dependence bought |
| W, second seed | 0.0589 | 0.1019 | −0.0126 | 0.023 | 0.022 | 0.29 | gain reproduces |
| B difference loss | 0.0590 | 0.1025 | −0.0240 | 0.025 | 0.023 | 0.21 | pair-difference error never moves; structure shrinks |
| C variance matching (weight 1) | 0.0588 | 0.1030 | −0.0348 | 0.031 | 0.033 | 0.47 | penalty too weak to matter |
| D = B + C, Fisher-z | 0.0598 | 0.1034 | −0.0420 | 0.027 | 0.028 | 0.40 | worst map error |
| N noise pinned −10 dB (added) | 0.0606 | 0.1032 | −0.0393 | 0.031 | 0.035 | 0.37 | flattens again by lowering seed power 4.5 dB |
| C2 variance matching ×30 (added), last state | 0.0623 | 0.1163 | −0.3201 | 0.069 | 0.081 | 1.22 | data-sized structure, much worse maps; best-on-val state is the BASE |

**Decision:** W beats the control by +0.0117 val map skill (threshold 0.005) → **W carried forward.** The gain is 0.0006 in map RMSE and comes with no change in seed structure.

The map-weight test from the earlier discussion, answered: the network did not raise seed power or lower noise to buy seed dependence (seed level fell 2 dB as in the control, noise unchanged), spectra held (0.0588 vs 0.0590) and training stayed stable. So the knob was neither under-used nor in a trade-off with the spectrum: the model has no useful seed dependence to buy.

## S3: uncertainty at the right level (from W, 3,000 steps each)

| arm | spec RMSE | map RMSE | map skill | case-to-case std | phase sens. | flip ratio |
|---|---|---|---|---|---|---|
| E line noise + noise prior | 0.0652 | 0.1033 | −0.0409 | 0.025 | 0.023 | 0.14 |
| F latents as specified | failed | | | | | |
| F2 latents, stabilised (added), seeds-only | 0.0659 | 0.1028 | −0.0302 | 0.023 | 0.013 | 0.14 |
| F2, diagnostic mode | 0.0644 | 0.1029 | | | | |

- **E works as a noise model, not as a map model.** The prior brought the broadband input noise to the paper's level (ASE 18.7, white 11.5 dB photons per bin; paper 20 and 10), 16 dB below the BASE, and the maps stayed where they were. The role of the inflated broadband noise is taken by pump amplitude noise of 2.6% per shot (seeds 1.1%; phases 0.013–0.015 rad; caps not reached). The 20–30 dB noise discrepancy of v4–v6 is therefore explained by a few percent of pump amplitude noise. Cost: spectrum 0.0652 vs 0.0588 after 3,000 steps (still improving at the last step).
- **F failed.** As specified it became unstable (gradient norms up to 1e16, 55 skipped steps, γP0 50 → 57); its kept state is step 100, before the encoder learned anything. The stabilised retry F2 trains cleanly, but its encoder outputs zeros (RMS latent 0.006 prior sd, largest 0.012): the model found no use for the measured spectrum, and the diagnostic mode equals the seeds-only mode (0.1029 vs 0.1028). There are no latent outliers to interpret; `latent_outliers.png` shows offsets of at most 0.1% pump power and 0.03 dB.

## FINAL: test (200) and band set (1,000), scored once

Scored 17:29–17:45, 1,024 shots, noise seed 2025, best-on-val states, bootstrap 95% intervals over cases. Spectrum / map RMSE; full tables with paired differences in `results_v7/metrics_v7.md`.

| model | test spec | test map [95% CI] | test map skill | band spec | band map [95% CI] | band map skill |
|---|---|---|---|---|---|---|
| BASE (= S1 input condition) | 0.0596 | 0.0952 [0.0923, 0.0979] | −0.027 | 0.0598 | 0.0885 [0.0873, 0.0896] | −0.011 |
| A control | 0.0590 | 0.0950 [0.0921, 0.0977] | −0.021 | 0.0585 | 0.0880 [0.0869, 0.0891] | −0.000 |
| **W map loss ×4** | 0.0593 | **0.0944** [0.0915, 0.0971] | −0.008 | **0.0584** | **0.0874** [0.0863, 0.0885] | **+0.012** |
| B difference loss | 0.0608 | 0.0950 [0.0921, 0.0977] | −0.022 | 0.0601 | 0.0882 [0.0871, 0.0892] | −0.005 |
| C variance matching | 0.0601 | 0.0954 [0.0926, 0.0982] | −0.031 | 0.0595 | 0.0885 [0.0874, 0.0896] | −0.011 |
| D = B + C, Fisher-z | 0.0611 | 0.0959 [0.0930, 0.0986] | −0.041 | 0.0611 | 0.0889 [0.0877, 0.0899] | −0.020 |
| E line noise | 0.0670 | 0.0957 [0.0927, 0.0983] | −0.036 | 0.0642 | 0.0886 [0.0875, 0.0897] | −0.014 |
| F2 latents, seeds-only | 0.0677 | 0.0951 [0.0921, 0.0976] | −0.023 | 0.0662 | 0.0884 [0.0873, 0.0894] | −0.009 |
| LLᵀ (v5 reference, 3-seed mean) | 0.0597 | 0.0815 [0.0787, 0.0842] | +0.248 | 0.0692 | 0.0819 [0.0808, 0.0830] | +0.134 |

Paired differences (RMSE, 95% interval; negative = better):

| | test map | band map | band spec |
|---|---|---|---|
| W − BASE | −0.0009 [−0.0011, −0.0007] | −0.0010 [−0.0012, −0.0009] | −0.0014 [−0.0018, −0.0011] |
| A − BASE | −0.0003 [−0.0004, −0.0001] | −0.0005 [−0.0006, −0.0004] | −0.0014 [−0.0017, −0.0011] |
| E − BASE | +0.0004 [+0.0000, +0.0008] | +0.0001 [−0.0001, +0.0003] | +0.0044 [+0.0035, +0.0053] |
| W − LLᵀ | +0.0129 [+0.0111, +0.0145] | +0.0056 [+0.0049, +0.0062] | −0.0108 [−0.0120, −0.0096] |
| BASE − LLᵀ | +0.0137 [+0.0120, +0.0154] | +0.0066 [+0.0060, +0.0072] | −0.0093 [−0.0107, −0.0080] |

- All physics models stay within 0.0015 of the BASE in map error. W is the best, with a small but clear gain over the BASE on both sets, and is the first physics network with positive map skill on the band set (+0.012). One seed on test; its second seed has the same val result.
- The gap to LLᵀ maps is unchanged in kind: +0.013 on test, +0.006 on the band set.
- The physics keeps its extrapolation advantage in spectrum: W beats LLᵀ on band-set spectra by 0.011.
- E and F2 pay 0.004–0.008 in spectrum for the physical noise level, with maps unchanged.
- Case-to-case std of the predicted maps on test/band: 0.023–0.032 for every physics model, against 0.092 / 0.084 raw in the data.

## What worked

- The diagnosis. Size-versus-pattern (`metrics_v7.md`, "Why flat maps win") turns "the physics maps are too flat" into a number: pattern correlation 0.17–0.20, for which the best achievable off-diagonal skill is 0.03–0.04.
- E: a physical noise budget (paper-level broadband noise + 2.6% pump amplitude noise) reproduces the same maps as the inflated broadband noise.
- W: a small, reproducible gain in map error at no spectrum cost.

## What failed

- Every objective meant to add seed structure (B, C, D, C2, N). Where structure was forced (C2, N at its start, S1b), the maps got worse; where the model had a way out, it took it.
- S1 as a route to better maps: no input condition helps the trained model.
- F: the measured spectrum, through four case-level offsets, carries nothing this model can use for the maps.

## The three points of the diagnosis

1. *Too little seed-specific structure.* Confirmed, and now explained: the amount is tunable (noise level), the pattern is not right, so the fit keeps the amount small.
2. *Maps depend on the kind of noise, spectra do not.* Confirmed by E: broadband noise can be swapped for pump amplitude noise with the maps unchanged. But the kind of noise changes the amount of structure, not its pattern.
3. *~0.06 RMS of experimental variability.* F was the test and found no case-level offset (pump power, seed power, noise, phase) that the measured spectrum reveals and the maps respond to. The variability is not in these four quantities, or not readable from the mean spectrum.

## Next steps

1. Find out what is wrong with the pattern. Take the −10 dB BASE and compare, per case, where its seed-specific structure sits against the data (the flip diagnostic says both peak ~17–20 px from the idler-pair pixel; check whether they peak in the same place). A wrong location points to dispersion or the detector axis, a wrong sign to phase conventions.
2. Close the escape routes and train again. The dispersion, Kerr and per-layer filter corrections were trainable in every arm (they are most of the 9,368 trainable parameters) and did not fix the pattern in 3,000 steps; in (N) the model took the cheaper route of lowering the seed power. Repeat (N) with the seed level bounded from below as well, and longer, so the only way to lower the error is to move the pattern. If the pattern correlation still does not rise, the error is in something the model cannot change (item 1).
3. Use LLᵀ's pattern as a teacher for the physics: its seed-specific part has correlation 0.53 with the data. Fit the physics to LLᵀ's noise-free maps on a dense seed grid, where the target has no measurement noise.
4. Keep E's noise model (paper-level broadband + pump amplitude noise) as the default and train it longer; it was still improving.
5. Drop: difference and variance penalties on the current model, case latents from the mean spectrum, input-condition scans on a model trained at nominal.

## Deviations from the brief

- **Session interruption 16:18–17:29.** The session ended while the last training run was finishing; about 70 minutes were lost. To meet the hard stop, the final scoring covers BASE, A, W, B, C, D, E and F2 (seeds-only). **Not scored on test/band:** N, C2 (last state), the second seed of W, the failed F, and F2's diagnostic mode (identical to seeds-only on val because the latents are zero). Their val results are in the tables above.
- Added arms: W (map loss ×4), N, C2, F2, and the no-training scan S1b. S1 took 16 minutes instead of 75, which paid for them.
- "S1 input condition alone" = BASE (nominal kept), so it has no separate row.
- One seed per arm, except W (two).

## Files

- `results_v7/`: `NOTES_v7.md`, `metrics_v7.md`, `metrics_v7.json`, `final/results_final.json`, `s1_flip.json`, `s1_scan.json`, `s1b_capacity.json`, `input_condition.json`, `s2_winner.json`, `runs/<name>/` (log, history, final.json, val predictions), `checkpoints/`.
- Plots: `phase_flip_fit.png`, `scan_results.png`, `capacity_scan.png`, `seed_structure.png`, `latent_outliers.png`, `example_maps_v7.png`.
- Code: `src/v7_common.py`, `v7_s1.py`, `v7_s1b.py`, `train_v7.py`, `v7_decide.py`, `v7_last.py`, `v7_final.py`, `v7_analyze.py`, `v7_runner.py`.
