# v8 live notes: root cause of the wrong seed-specific map pattern

Started 2026-11-15 18:28 (system clock). No time limit given. Keep-awake on, one GPU job at a time through `results_v8/queue`.
Data used: the non-band measurement pool with test and band-set cases removed (43,189 cases) and the 70 non-band val cases. **No test or band labels are read anywhere in v8.**
Score used throughout: seed-specific part = map − train-mean map on off-diagonal pixels; *pattern correlation* = its correlation with the measurement; *size* = RMS ratio model / data.

## Step 1 — ceiling (18:31, `src/v8_step1.py`, `step1_ceiling.json`)

Pairs of measured cases with nearly the same seeds:

| pair tolerance | pairs | shared variance R | pattern correlation a perfect model could reach (√R) |
|---|---|---|---|
| 0.03 nm, 0.1 rad | 207 | 0.607 | 0.78 |
| 0.05 nm, 0.1 rad | 551 | 0.597 | 0.77 |
| 0.05 nm, 0.2 rad | 1,500 | 0.552 | 0.74 |
| 0.05 nm, 0.8 rad | 1,500 | 0.439 | 0.66 |
| 0.05 nm, any phases | 1,500 | 0.138 | 0.37 |

- A perfect seeds → map model could reach pattern correlation ≈ 0.78 and off-diagonal skill ≈ 0.6. LLᵀ: 0.53 and 0.27. Physics network: 0.17 and 0.02. **There is as much room above LLᵀ as LLᵀ has above nothing.**
- Same wavelengths with unrelated phases share only 0.14–0.16: about three quarters of the repeatable structure is set by the seed phases.
- Drift: for 0.05 nm / 0.2 rad pairs R is 0.61 when the two measurements are close in time (index gap < 11,000), 0.57 in the middle, 0.49 far apart.

## GPU job 1 (18:31–18:43, `src/v8_gpu1.py`)

BASE predictions for 60 same-wavelength groups of the pool (5,524 cases, 512 shots), an 8×8 phase grid at each group's anchor (256 shots), both at the calibrated input noise and 10 dB below; val predictions for the BASE with groups of learned corrections removed.

## Steps 2, 4, 5 (18:45, `src/v8_diag.py`, `diag.json`)

**Variance budget** (mean squared seed-specific signal per pixel, ×1e-3; 12 phase harmonics cos(mφ1 + nφ2)):

| | total | wavelength-only part | phase-dependent part | remainder |
|---|---|---|---|---|
| measured | 9.51 | 1.25 | 3.29 | 4.97 (noise, drift, blur inside a group) |
| LLᵀ | 4.01 | 1.23 | 2.57 | 0.20 |
| physics (BASE) | 0.96 | 0.50 | 0.32 | 0.13 |
| physics, noise −10 dB | 3.20 | 0.88 | 1.50 | 0.82 |

Largest measured harmonics: (1,0) 0.89, (1,−1) 0.84, (0,1) 0.58, (2,−1) 0.30, (1,−2) 0.30. The measured maps depend on each seed's own phase as strongly as on the phase difference.

**Match of each part** (pattern correlation with the measured part):

| | wavelength-only part | (1,0) | (0,1) | (1,−1) | same three with a free phase rotation per group |
|---|---|---|---|---|---|
| LLᵀ | +0.84 | +0.76 | +0.70 | +0.69 | 0.77 / 0.71 / 0.71 |
| physics (BASE) | +0.46 | +0.18 | +0.12 | +0.09 | 0.20 / 0.15 / 0.14 |
| physics, noise −10 dB | +0.38 | +0.10 | +0.06 | +0.06 | 0.14 / 0.10 / 0.12 |

- **Step 2 (delay / phase offset): ruled out.** The model-to-data rotation angles sit at zero (mean +0.05, +0.06 rad for (1,0), (0,1); consistency 0.91, 0.80), so the phase convention is right. A free rotation per group barely helps. No delay explains the angles better than shuffled groups do (best −0.1 to −0.2 ps, score at or below the 95% level of the shuffles).
- **Per-group phase alignment, cross-validated:** letting every group choose its own offsets (δ1, δ2) lifts the physics from 0.134 to 0.136 (noise −10 dB: 0.094 → 0.102). LLᵀ control: 0.531 → 0.532; with the phase sign flipped LLᵀ drops to 0.24, so the test does detect phase errors. No per-seed phase correction can fix the physics.
- **Step 4 (location): ruled out.** The map of *where* the correlation responds to phase matches the measured one at 0.74 (BASE) and 0.79 (−10 dB) (LLᵀ 0.93), with the best diagonal shift 0 px and the best stretch about the pump within 2.5% of 1. The signed pattern peaks at zero shift too (0.13 at 0, falling on both sides).
- **Step 5 (which phase combinations):** the model has the same harmonics as the data but 10× too little power in them at the calibrated noise, and at −10 dB, where the power is closer, the pattern in each harmonic is still unrelated to the measured one.

So the physics puts phase-dependent structure in the right places with the right phase convention, and the pattern inside those places is wrong. `harmonic_maps.png`: the measured structure is smooth curved fringes hugging the diagonal; the physics gives a blocky cross pattern tied to single wavelengths.

## Step 6 — plain physics and ablations (val, `val_variants.npz`)

| variant | spec RMSE | pattern corr (map) | seed-specific spectrum corr |
|---|---|---|---|
| BASE | 0.0604 | +0.169 | +0.68 |
| all learned corrections off | 0.1089 | +0.012 | +0.06 |
| branch off | 0.2111 | +0.018 | |
| filters off | 0.1196 | +0.023 | |
| dispersion / Kerr corrections off | 0.0754 | +0.128 | |
| gates off | 0.0628 | +0.066 | |

With the learned corrections removed (calibration not refitted) nothing of the seed-specific map or spectrum is left. Everything the network knows about the seed-specific pattern is carried by the learned branch and filters.

## Step 3 — scan of physical assumptions (18:54–19:03, `src/v8_scan.py`, `scan.json`)

Frozen BASE at noise −10 dB (pattern corr 0.095 there), 70 val cases, 512 shots, one factor at a time, 190 settings: pump power ±20%, β2 ±20%, β3, seed power, seed and pump duration ×0.25–4, seed delay ±0.05–1 ps, seed phase linear and quadratic in frequency, seed–pump phase offset, phase sign, chirp, detector resolution ×0.5–2, detector noise, white noise shape, pump and seed wavelength, and 56 mixes of per-shot pump/seed amplitude and phase noise at −10 and −20 dB.
**Nothing raises the pattern correlation above 0.12.** None of the propagation or input assumptions is the cause.

## The measurement (19:00) — from the paper's Methods

- Single-shot spectra come from a time stretch (dispersive Fourier transform): 420 ps/nm, 5 GHz photodiode, 6 GHz oscilloscope at 20 GSa/s. Real resolution 0.48 nm (200 ps), one sample every 0.12 nm (50 ps). 1,000 shots per map.
- Pump and seeds are cut from one 80 fs pulse by flat-top filters (74 GHz and 37 GHz), so they are sinc-shaped, not Gaussian. Seeds 25 dB below the pump. The input noise is EDFA ASE filtered to 1544.5–1557.5 nm.
- The paper's own networks predict the map from the measured mean spectrum at 4.0% and from the seeds at 8.1%.

## The mechanism (19:00, `src/v8_jitter.py`, `v8_jitter2.py`)

If each shot's recorded spectrum is shifted sideways by a small random amount δ, pixel i changes by −s′ᵢδ, and the correlation gains the term t²·uᵢuⱼ with u = (ds/dpixel)/s. One parameter, no fibre physics, spectrum = the measured mean spectrum of the same case:

| input spectrum | pattern corr | map RMSE (val) |
|---|---|---|
| measured (3,000 pool cases) | **+0.47–0.48** | |
| measured (70 val cases) | +0.455 | 0.0907 |
| LLᵀ-predicted | +0.279 | 0.0982 |
| physics-predicted (BASE) | +0.175 | 0.1005 |
| reference: LLᵀ map | +0.526 | 0.0863 |
| reference: train-mean map | 0 | 0.1012 |
| half LLᵀ map + half formula with the measured spectrum (no fitting) | +0.600 | 0.0812 |

- A sideways shift of the trace explains about as much of the measured seed-specific map structure as the whole LLᵀ network does. The fitted shift is 2–4 pixels in units of the intrinsic relative fluctuation, i.e. a few tenths of a pixel (10–20 ps) if the intrinsic fluctuation is ~10%. An oscilloscope sampling every 50 ps without locking each pulse to the sampling clock gives exactly this (σ = 14 ps).
- The physics model's detector has resolution, gain and additive noise, and no shift. The effect it is missing is in the measurement, not in the fibre.
- It needs the slopes of the mean spectrum. Predicted spectra are not good enough: seed-specific spectrum correlation with the measurement 0.74 (LLᵀ), 0.68 (BASE), slopes 0.74 and 0.61; measured-vs-measured ceiling 0.83 (0.81 for slopes).

## Causal test in the physics model (19:03–19:09, `src/v8_scan2.py`, `scan_jitter.json`)

Per-shot shift added to the BASE's detector (`MRModelV7._detect`), no training, 70 val cases, 1,024 shots:

| shift (px) | pattern corr | map skill | spec RMSE |
|---|---|---|---|
| 0 | +0.169 | −0.0301 | 0.0604 |
| 0.3 | +0.175 | −0.0278 | 0.0605 |
| 0.5 | +0.184 | −0.0207 | 0.0606 |
| 1.0 | +0.201 | −0.0081 | 0.0615 |
| 1.5 | +0.202 | −0.0088 | 0.0632 |

Monotonic gain, small. A stretch about the pump adds little. The network's inflated broadband noise swamps the shift term and its spectrum slopes are not accurate enough; both need training to change.

## Step 7 — training with the mechanism in place

**(J) physics + learnable trace jitter (19:09–19:28).** From `W_s0`, loss of W (map ×4), branch frozen, 3,000 steps, jitter (shift, stretch) initialised at 0.3 / 0.1 px.
Result (best step 2800, 70 val cases, 1,024 shots): spec 0.0591, map 0.1005, **map skill +0.0150** (W −0.0138, BASE −0.0301); learned shift 1.04 px, stretch 0.09 px. Stable (median gradient norm 11). Spectrum unchanged (W 0.0588). First physics network with positive in-range map skill. The seed-structure metrics of v7 do not move (case std 0.028, phase sens. 0.025): the gain comes from the right kind of structure, not from more of it.

**J, pattern numbers** (`val_table.json`): pattern correlation 0.233 (W 0.196, BASE 0.169), size 0.30, spectrum correlation 0.70, slope 0.62.

## LLᵀ with the jitter term (19:28–19:57, `src/v8_llt_jit.py`, `llt_jitter.json`; 2,989 training cases, 3 seeds each, val)

| model | val spec | val map | map skill | pattern corr |
|---|---|---|---|---|
| plain LLᵀ (control, same schedule) | 0.0561 | 0.0862 | +0.275 | 0.531 |
| + jitter term from its own predicted spectrum | 0.0553 | 0.0865 | +0.270 | 0.528 |
| same, map loss not reaching the spectrum head | 0.0557 | 0.0861 | +0.277 | 0.534 |
| same, jitter strength initialised at 2 | 0.0561 | 0.0861 | +0.278 | 0.533 |
| + jitter term from the **measured** spectrum (diagnostic mode) | 0.0560 | 0.0792 | +0.388 | 0.622 |
| same, strength initialised at 2 | 0.0562 | **0.0788** | +0.394 | 0.626 |
| physics spectrum + residual, plain map head | 0.0564 | 0.0870 | +0.261 | 0.519 |
| physics spectrum + residual, jitter term | 0.0559 | 0.0873 | +0.257 | 0.516 |

- With the true fine structure of the spectrum, one structural term beats plain LLᵀ by 0.0074 in map RMSE. Fed by a predicted spectrum it adds nothing: LLᵀ already learns directly whatever of the map is predictable from the seeds at this data size.
- Best step is 750–1,250 of 6,000 in every run: LLᵀ overfits within a few epochs of 2,989 cases.

## Data scaling of LLᵀ (20:00–20:08, `src/v8_llt_scale.py`; diagnostic outside the 2,989-case protocol, val)

| training cases | val spec | val map | map skill | pattern corr | spectrum corr | slope corr |
|---|---|---|---|---|---|---|
| 3,000 | 0.0547 | 0.0849 | +0.297 | 0.548 | 0.750 | 0.736 |
| 10,000 | 0.0495 | 0.0788 | +0.394 | 0.628 | 0.800 | 0.780 |
| 40,000 | 0.0471 | 0.0733 | +0.476 | 0.690 | 0.821 | 0.799 |

The jitter term from the network's own spectrum changes nothing at any size (0.0849 / 0.0795 / 0.0736). A plain data-driven network closes most of the gap to the ceiling (0.78) when it has 13× more cases. At 2,989 cases LLᵀ is limited by data.

## Drift and what differs between acquisitions (19:47–20:10, `v8_drift.py`, `v8_drift2.py`, `v8_jitter3.py`, `v8_pairdiff.py`)

Same-seed pairs (0.1 nm, 0.4 rad) by time gap:

| gap (cases) | ≈ time | spectrum R | slope R | map R |
|---|---|---|---|---|
| 0–100 | < 6 min | 0.86 | 0.86 | 0.68 |
| 300–1,000 | 18–58 min | 0.79 | 0.78 | 0.60 |
| 3,000–10,000 | 3–10 h | 0.73 | 0.70 | 0.54 |
| 30,000–60,000 | 29–58 h | 0.57 | 0.51 | 0.43 |

- Drift over hours to days removes a third of the repeatable spectrum structure. The physics network's drift spline has one knot per 3,750 cases (3.6 h), LLᵀ has none.
- What LLᵀ's spectrum misses is not recoverable from training cases nearby in time: residual scores of neighbouring training cases (14 cases ≈ 50 s apart) correlate 0.02–0.22, and a time-local correction lowers the val spectrum error only 0.0550 → 0.0543 (the case's own six scores would give 0.0233). The residual is model error in the fine dependence on seeds, plus a state of each acquisition that its neighbours do not share.
- That state is visible directly: for 431 pairs with the same seeds (0.03 nm, 0.15 rad) the two mean spectra differ by RMS 0.063. A sideways shift alone explains 31% of the difference (RMS 0.92 px between the two), shift + level 41%, + stretch about the pump 46%. Each acquisition has its own trace offset of roughly 0.65 px (0.08 nm) and its own power level.
- Consequence for spectra: the part of a measured spectrum no seeds-only model can predict is about 0.045 RMS (0.063/√2). The models are at 0.055–0.060. **Spectrum accuracy is close to its floor.**
- Consequence for maps: the jitter formula scores 0.495 with a case's own spectrum, 0.297 with the spectrum of its same-seed partner (0.345 when the partner is close in time), and the partner's map itself 0.555. Most of what the formula gains from the measured spectrum is acquisition-specific and not available to a seeds-only model.

## Phase dependence of the mean spectrum (19:51, `v8_spec_harm.py`)

| | wavelength-only part: match | phase part: power (×1e-3) | match of (1,0), (0,1), (1,−1) |
|---|---|---|---|
| measured | | 1.92 | |
| LLᵀ | 0.949 | 1.55 | 0.82, 0.80, 0.78 |
| physics (BASE) | 0.950 | 0.79 | 0.70, 0.59, 0.53 |
| physics, noise −10 dB | 0.841 | 1.99 | 0.54, 0.48, 0.43 |

The physics network's spectrum is as good as LLᵀ's on the wavelength-only part. Its phase-dependent part is right in kind (0.5–0.7 match, correct phase convention) and too weak (41% of the measured power). The fibre physics is not badly wrong; the map was wrong because the measurement effect that turns spectrum slopes into correlations was missing, and the slopes that matter most (phase-dependent ones) are the network's weakest part.

## Step 7, remaining runs (20:08–20:46)

| run | change | val spec | val map | map skill | pattern corr | slope match | learned shift / stretch | noise, seed level |
|---|---|---|---|---|---|---|---|---|
| J | W + learnable trace shift | 0.0591 | 0.1005 | +0.0150 | 0.233 | 0.623 | 1.04 / 0.09 px | −36.4 dB, −30.0 dB |
| JE | E + learnable trace shift (noise prior, line noise kept) | 0.0641 | 0.1024 | −0.0228 | 0.170 | 0.547 | 0.94 / 0.23 px | −54.6 dB, −32.7 dB |
| JS | J + spectrum-slope loss (weight 3) | 0.0582 | 0.1007 | +0.0106 | 0.224 | 0.650 | 0.85 / 0.17 px | −36.9 dB, −29.8 dB |

For reference: W 0.0588 / 0.1019 / −0.0138 / 0.196 / 0.641; E 0.0652 / 0.1033 / −0.0409 / 0.141 / 0.552; LLᵀ 0.0550 / 0.0862 / +0.275 / 0.526 / 0.744.
- JE: best step 1600 of 3000; the seed level kept falling (−30.5 → −32.7 dB). The shift helps the physical-noise model (+0.018 skill over E) but it stays behind J.
- JS: slope match up 0.03, spectrum best of the physics networks, map as J.
- Per-case registration check (uses the measured spectrum): fitting a shift, level and stretch per val case takes the val spectrum error of J from 0.0591 to 0.0486 and of LLᵀ from 0.0550 to 0.0432; fitted shifts 0.74–0.84 px RMS.

**20:47 closed.** `SUMMARY_v8.md` written. Not run: unfreezing the branch with the shift in place, sinc-shaped pulses and one-sided ASE, shift-registered targets, finer drift spline. No test or band scoring in v8.
