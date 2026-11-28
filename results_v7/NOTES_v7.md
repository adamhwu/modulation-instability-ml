# v7 live notes

Run started 2026-11-15 12:06:35 (system clock). Hard stop 18:06:35.
Goal: give the physics model seed-specific map structure. BASE = v6 pooled-shots network, seed 0 (`P_s0`), learned branch frozen in every training stage.

## Setup (12:06–12:20)

- Keep-awake on until 18:15; one GPU job at a time through `results_v7/queue` (`src/v7_runner.py`).
- New code: `src/v7_common.py` (input conditions, line noise, case latents, seed-structure metrics), `src/v7_s1.py` (S1), `src/train_v7.py` (S2/S3), `src/v7_decide.py` (S2 decision), `src/v7_final.py` (single scoring), `src/v7_analyze.py`.
- CPU checks: nominal input field equals the v6 one (relative difference 1e-8); training arms C, D, F, W ran 3–4 steps each; checkpoint resume works.
- Change made after the first smoke test: the variance-matching penalty removes the expected finite-shot sampling variance from the model's batch std (at 8 shots the raw model std was 0.12, all of it sampling noise).

## S1 (12:10– )

S1 finished 12:26 (16 min instead of the planned 75; the 30-case screen takes ~12 s per setting).

**S1.1 phase-flip diagnostic** (30 groups of 40 training-pool cases, both seeds within 0.1 nm, idler pixels more than 4 apart; BASE at 512 shots):
- Data: the correlation at the idler-pair pixel does follow a + b·cos(Δφ − c), median amplitude b = 0.120, but Δφ explains only ~10% of that pixel's variance (median R² 0.096). Top groups reach b = 0.22–0.32.
- BASE: median b = 0.029, ratio to data 0.24. The model's flip is a quarter of the measured one.
- Phase shift c_model − c_data: circular mean −0.84 rad, but consistency over groups is 0.19 (1 = identical in every group). No consistent shift, so no seed–pump phase offset estimate comes out of the Δφ fit. (A global offset cancels in Δφ anyway; the φ1+φ2 fit, which would carry it, has R² 0.03 in the data.)
- Location: the pixel with the strongest phase dependence sits a median 17 px (data) and 20 px (BASE) from the idler-pair pixel. The idler-pair pixel is not where the phase dependence is strongest, in the data or the model.

**S1.2 scan** (BASE frozen, 30 val cases, 512 shots; 28 single-factor settings + 5×5 joint grid):
- Influence (range of val map skill): pump wavelength 0.122, phase offset/sign 0.068, delay 0.060, seed wavelength 0.031, duration 0.012, chirp 0.004. Joint grid over pump wavelength × phase offset.
- Every departure from nominal in pump wavelength, delay and seed wavelength makes things worse: the trained BASE sits at a sharp optimum at the nominal inputs (spectrum error rises from 0.053 to 0.07–0.10 away from it).
- None of the factors moves the seed-structure metrics: case-to-case std stays 0.025–0.034 (target 0.075), phase sensitivity 0.026–0.033 (data 0.072).
- Confirmation on 70 val cases at 1,024 shots: nominal map skill −0.0301 (spec 0.0604, map 0.1028, case std 0.0256, phase sens. 0.0281, flip ratio 0.37); best candidate (positive chirp) −0.0284. Gain +0.0016 < 0.01.

**DECISION: nominal input conditions kept for S2–S3.** `S1cond` = BASE, so it is not scored separately at the end.

Reading: the missing seed structure is not a mis-set input condition that a frozen model can reveal. Caveat: the BASE was trained at the nominal inputs, so its calibration has absorbed them; the scan tests "is there a better input for this trained model", not "what are the true inputs".

## S2 (12:26– ) — 3,000 steps each, from BASE, nominal inputs, branch frozen

Queue order: A (control), W (map loss ×4, the test from the earlier discussion), B (difference loss), C (variance matching), D (B + C in Fisher-z space).

**12:46 (A) control done** (best step 2900): val spec 0.0590, map 0.1025, map skill −0.0255 (BASE −0.0301); case std 0.0271, phase sens. 0.0295, flip ratio 0.41. 0.33 s/step, 11.1 GB, median gradient norm 8. During the run the seed level drifted down (−27.1 → −29.2 dB) and the input noise up (−37.4 → −35.7 dB): with the standard loss the model keeps moving toward flatter maps.

## S1b (added, 12:46–12:55, no training): can the frozen BASE reach the data's seed structure at all?

Global offsets on every case, 70 val cases, 1,024 shots (`s1b_capacity.json`, `capacity_scan.png`):

| seed power | input noise | spec RMSE | map RMSE | map skill | case std (target 0.075) | phase sens. (data 0.072) | flip ratio |
|---|---|---|---|---|---|---|---|
| +0 dB | +0 dB | 0.0604 | 0.1028 | −0.030 | 0.026 | 0.028 | 0.37 |
| +0 dB | −10 dB | 0.0782 | 0.1142 | −0.273 | 0.055 | 0.076 | 0.97 |
| +0 dB | −20 dB | 0.0929 | 0.1400 | −0.912 | 0.095 | 0.138 | 1.99 |
| +0 dB | −30 dB | 0.0979 | 0.1620 | −1.560 | 0.122 | 0.170 | 2.16 |
| +3 dB | +0 dB | 0.0629 | 0.1040 | −0.056 | 0.025 | 0.031 | 0.36 |
| +6 dB | +0 dB | 0.0723 | 0.1061 | −0.099 | 0.025 | 0.035 | 0.32 |
| +10 dB | +0 dB | 0.0892 | 0.1088 | −0.155 | 0.029 | 0.044 | 0.30 |
| +10 dB | −10 dB | 0.1021 | 0.1286 | −0.614 | 0.073 | 0.118 | 0.98 |

- The input noise level sets the seed structure. 10 dB less noise gives the data's phase sensitivity (0.076 vs 0.072) and the data's idler flip amplitude (ratio 0.97); 20–30 dB less (the paper's level) gives 2× too much.
- Seed power alone does almost nothing to the structure (case std 0.025 → 0.029 for +10 dB) and costs spectrum.
- With the structure at the right size the maps are worse (0.114 vs 0.103): the structure the physics produces is in the wrong place or has the wrong pattern, so the fit prefers to bury it under noise. Flat maps are the model's hedge against structure it gets wrong. (No retraining here: the other parameters were calibrated at the high noise level.)

**Consequence:** added S2 arm (N): input noise level and shape pinned 10 dB below the BASE, everything else as (A). It asks whether the rest of the model can make the structure correct once it cannot be hidden. Queued after D.

## S2 continued

**13:14 (W) map loss ×4 done** (best step 2900): val spec 0.0588, map 0.1019, map skill −0.0138 (A −0.0255, BASE −0.0301); case std 0.0275, phase sens. 0.0278, flip ratio 0.37. The three things to watch:
- Seed power / noise: the network did not buy seed dependence. Seed level went down as in the control (−27.1 → −29.0 dB), input noise stayed at −37.4 dB.
- Spectrum cost: none (0.0588 vs 0.0590 for the control).
- Stability: fine (median gradient norm 11.5, no skipped steps).
So the map weight was not an under-used knob for seed structure: the map error improves by 0.0006 with no change in case-to-case variation or phase sensitivity.

**13:32 (B) difference loss done** (best step 2400): val spec 0.0590, map 0.1025, map skill −0.0240; case std 0.0246, phase sens. 0.0230, flip ratio 0.21. The pair-difference error never moved (0.127 → 0.121–0.127 over the run; a model that predicts identical maps for both members scores the same). The structure got smaller, not larger: asked to match differences it cannot predict, the model shrinks its own differences (seed level −27.1 → −29.4 dB).

**13:52 (C) variance matching, weight 1, done** (best step 2800): val spec 0.0588, map 0.1030, map skill −0.0348; case std 0.0312, phase sens. 0.0332, flip ratio 0.47. The penalty stayed at 0.0024–0.0029 (map loss ~0.10) and the model's noise-corrected batch std moved only 0.021 → 0.025 (target 0.074): at weight 1 the penalty is too weak to matter. Slight gain in structure (+0.004 case std), slight loss in map error.
Added (C2): the same with weight 30, queued after (N).

**14:12 (D) difference + variance, Fisher-z map loss, done** (best step 2600): val spec 0.0598, map 0.1034, map skill −0.0420; case std 0.0270, phase sens. 0.0280, flip ratio 0.40. Worst S2 arm in map error; no structure gain. Pair-difference error flat at 0.128–0.132.

**14:12– (N) noise pinned 10 dB lower.** Start: val 0.0785 / 0.1148. Within 1,000 steps: 0.0640 / 0.1046, and the seed level falls −26.9 → −29.7 dB (pump jitter 0.32% → 0.4–0.5%). With the noise route closed the model flattens through the seed power instead.

**14:31 (N) noise pinned 10 dB lower, done** (best step 2900): val spec 0.0606, map 0.1032, map skill −0.0393; case std 0.0310, phase sens. 0.0351, flip ratio 0.37. Seed level ended at −31.4 dB (4.5 dB below the BASE), pump jitter 0.55%. The structure that the lower noise exposed at the start (case std 0.055, phase sens. 0.076) was removed again by lowering the seed power. Stable throughout.

**14:55 (C2) variance matching ×30 done.** The penalty works: noise-corrected batch std 0.021 → 0.064 (target 0.074), reached by lowering the input noise −37.4 → −40.9 dB. Val map error rose to 0.114–0.122 during the run, so the best-on-val state is step 0 = the BASE itself (`C2_s0` = BASE; not scored separately).
`C2last_s0` = the last state (step 3000), evaluated as its own entry (`src/v7_last.py`): val spec 0.0623, map 0.1163, map skill −0.3201; case std 0.0689, phase sens. 0.0814, flip ratio 1.22. Data-sized structure, clearly worse maps.

**Size vs pattern (added analysis, val; `metrics_v7.md`)**: seed-specific part = map − train-mean map, off-diagonal. Physics models: size 0.28–0.34 of the data's, pattern correlation with the data 0.17–0.20. BASE with noise −10 dB: size 0.57, correlation 0.095; −20 dB: size 0.97, correlation 0.052. LLᵀ: size 0.62, correlation 0.53. For a pattern correlation c the error-minimising size is c itself, so a physics model with c ≈ 0.2 should have size ≈ 0.2–0.3. That is where every arm ends up. Flat maps are the optimum given how little of the physics' seed-specific pattern matches the measurement; the extra structure that lower noise brings out is almost uncorrelated with the data.

**14:56 S2 DECISION** (val map skill, 70 cases, 1,024 shots): A −0.0255, W −0.0138, B −0.0240, C −0.0348, D −0.0420, N −0.0393, C2 = BASE −0.0301. Best candidate W, gain +0.0117 ≥ 0.005 → **W carried forward**. Note the gain is 0.0006 in map RMSE with no change in the seed-structure metrics; second seed `W_s1` queued after E and F.

## S3 (14:56– ) — from W_s0, loss of W (map ×4), 3,000 steps

**15:14 (E) line noise + noise prior done** (best step 3000 = last; still improving): val spec 0.0652, map 0.1033, map skill −0.0409; case std 0.0252, phase sens. 0.0230, flip ratio 0.14.
- The prior moved the broadband input noise to the paper's level within 500 steps: −37.4 → −53.4 dB (ASE 18.7, white 11.5 dB photons per bin; paper 20 and 10).
- Learned line noise: pump amplitude 2.6%, seed amplitude 1.1%, pump phase 0.013 rad, seed phase 0.015 rad (caps 10% and 0.5 rad not reached). Pump jitter 0.19% (cap 1%).
- So the maps stay as flat with 16 dB less broadband noise: the pump amplitude noise (2.6% in field = 5% in power per shot) takes over the role the inflated broadband noise had. The calibrated broadband level is now physical; the price is the spectrum (0.0652 vs 0.0588 for W) after 3,000 steps.
- Seed structure did not improve; the idler flip got weaker (ratio 0.14).

**15:33 (F) case latents FAILED as specified.** Gradient norms grew from 1e3 (step 500) to 1e16 (step 2500), 55 steps skipped, γP0 drifted 50 → 57, val spectrum 0.078–0.083. Kept state = step 100 (val spec 0.0667, map 0.1037, map skill −0.0495; diagnostic mode 0.0672 / 0.1042), where the encoder has not learned anything (KL 0.006), so its latents say nothing. Cause (reading): sampled per-case pump-power and noise offsets while the noise prior is pulling the broadband level down 15 dB make the gain, and with it the gradients, swing from case to case.

**15:35 (F2) queued** after `W_s1`: starts from `E_s0`, deterministic latents limited to ±2 prior sd, encoder learning rate 1e-4. One retry; if it also fails, F is reported as failed.

**15:54 `W_s1` (second seed of the S2 winner) done** (best step 2800): val spec 0.0589, map 0.1019, map skill −0.0126; case std 0.0229, phase sens. 0.0224, flip ratio 0.29. The W gain reproduces (−0.0138 and −0.0126 vs −0.0255 for A); seed structure does not improve.

**16:18 (F2) stabilised latents done** (best step 2600): val spec 0.0659, map 0.1028, map skill −0.0302; case std 0.0228, phase sens. 0.0133, flip ratio 0.14; diagnostic mode 0.0644 / 0.1029. Stable (median gradient norm 12, no skipped steps). But the encoder outputs zeros: RMS latent over the 70 val cases 0.006 / 0.001 / 0.007 / 0.000 prior sd (pump power, seed power, noise, phase), largest 0.012. The model has no use for the measured spectrum; diagnostic = seeds-only. Line noise: pump amplitude 2.2%, seeds 0.7%; broadband noise at the paper's level (ASE 19.1, white 11.5 dB photons).

## Interruption 16:18 → 17:29

The session ended while F2 was finishing. The queue was empty by then (all 15 jobs done), keep-awake stayed on. Work resumed at 17:29 with 37 minutes to the hard stop.

**Dropped for time (lowest priority first):** test/band scoring of `W_s1` (second seed), `C2last_s0`, `N_s0` (added arms), `F_s0` (failed; kept state = W + 100 steps) and F2's diagnostic mode (identical to seeds-only on val, latents are zero). Their val results stay in the tables.

## FINAL (17:29– )

`src/v7_final.py` started 17:29:47, run directly (the queue runner had exited): BASE, A, W, B, C, D, E, F2 (seeds-only), 1,024 shots, noise seed 2025. A dry run on val cases (no test or band labels) passed at 12:29.

**17:45 FINAL done** (15.2 min, no failures; `final/results_final.json`). Test spec / map, band spec / map:
BASE 0.0596 / 0.0952, 0.0598 / 0.0885 · A 0.0590 / 0.0950, 0.0585 / 0.0880 · W 0.0593 / 0.0944, 0.0584 / 0.0874 · B 0.0608 / 0.0950, 0.0601 / 0.0882 · C 0.0601 / 0.0954, 0.0595 / 0.0885 · D 0.0611 / 0.0959, 0.0611 / 0.0889 · E 0.0670 / 0.0957, 0.0642 / 0.0886 · F2 0.0677 / 0.0951, 0.0662 / 0.0884 · LLᵀ (v5 scoring) 0.0597 / 0.0815, 0.0692 / 0.0819.
W − BASE maps: test −0.0009 [−0.0011, −0.0007], band −0.0010 [−0.0012, −0.0009].

**17:46 analysis written** (`metrics_v7.md`, `metrics_v7.json`, `seed_structure.png`, `latent_outliers.png`, `example_maps_v7.png`). `SUMMARY_v7.md` written. Keep-awake released, no GPU jobs left. Run closed before the 18:06 hard stop.
