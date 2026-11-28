# v4 run notes (2026-11-10 19:07 → hard stop 2026-11-11 08:07)

Live notes in chronological order. The summary is `SUMMARY_v4.md`. Everything here is val only (100 cases); test is scored once at the end. "Map RMSE" is in the paper's units (maps rescaled (r+1)/2). The train-mean predictor scores val spectrum 0.0846 / map 0.0988.

## 19:13 P0: regime diagnostics (no training)

### 1. Case-to-case variation: the model maps barely change from case to case

Off-diagonal per-pixel std across the 100 val cases, noise-corrected (data: 0.016 noise removed; ABC: its own 1,024-shot Monte Carlo noise of 0.020 removed):

| | map std | ratio to data | spectrum std | ratio to data |
|---|---|---|---|---|
| measured data | 0.096 | 1 | 0.056 | 1 |
| v2 ABC seed 0 / 1 / 2 | 0.024 / 0.016 / 0.020 | **0.25 / 0.16 / 0.21** | 0.035 / 0.029 / 0.033 | 0.64 / 0.52 / 0.60 |
| v3 sigma cone | 0.046 | 0.48 | 0.037 | 0.67 |
| MLP, 300 cases (3 seeds) | 0.037–0.039 | 0.38–0.41 | 0.025–0.043 | 0.44–0.77 |
| MLP, 2,989 cases | 0.057 | 0.60 | 0.045 | 0.81 |

The physics model's maps vary 4–6× less than the measured maps. Its spectra vary about 40% less.

### 2. Seed-phase sensitivity: the model responds to φ2 about a third as strongly as the data

- **Pure φ2 sweep (8 values, 10 val cases, common random numbers).** The ABC map changes by 0.026 RMS at Δφ2 = π/4 and 0.035 at π. The per-pixel std over the sweep is 0.020 (s0), 0.015 (s1), 0.017 (s2). For the v3 sigma model the change is 0.059 RMS at π.
- **Measured neighbours.** For each val case I took pool cases with both seeds within 0.1 nm and |Δφ1| < 0.5 rad (up to 40 per case), and evaluated the model on exactly those inputs.

| \|Δφ2\| bin | 0–π/4 | π/4–π/2 | π/2–3π/4 | 3π/4–π |
|---|---|---|---|---|
| data: RMS map difference | 0.083 | 0.099 | 0.111 | 0.110 |
| ABC s0 on the same inputs | 0.026 | 0.031 | 0.033 | 0.037 |
| v3 sigma on the same inputs | 0.048 | 0.054 | 0.058 | 0.059 |

- **What the table means.** The phase-driven part of the data's map change is sqrt(0.110² − 0.083²) ≈ 0.072, against 0.026 for ABC and 0.034 for sigma.
- **A second finding: the data has a large irreducible component.** Measured maps with near-identical inputs differ by 0.083–0.089 RMS. On 2,820 pool pairs this is almost independent of how far apart in the acquisition the two cases were (0.083 at 100–1,000 cases apart, 0.095 at >20,000 apart; Spearman 0.14). That implies about **0.06 RMS of per-map variation that no seeds → map model can predict**. It is much larger than the 0.016 noise floor used in v3, and probably comes from shot-to-shot experimental conditions (EDFA), not slow drift. This bounds every model's achievable map RMSE from below at roughly 0.06.

### 3. Calibrated noise budget: the model's noise is 20–30 dB above the paper's simulation settings

v2 ABC seed 0 (seeds 1 and 2 and v3 sigma are similar; seed 1 is 4–7 dB noisier). P0 = γP0/γ = 50.6/8.4 = 6.0 W; pump energy 77 pJ (6.0e8 photons).

| quantity | calibrated model | paper simulation (expt where noted) |
|---|---|---|
| input noise, expt ASE band 1544.5–1557.5 nm | **42.5 dB = 18,000 photons / 10 GHz bin** | ASE 100 photons/bin (20 dB) |
| input noise, outside that band | 36.2 dB = 4,200 photons/bin | white 10 photons/bin (10 dB) |
| total noise / pump energy | −19.7 dB | — |
| noise spectrum peak | 1551.1 nm (inside the ASE filter band) | ASE band (expt) 1544.5–1557.5 nm |
| per-shot pump jitter | **4.5% (bound 5%)** | not modelled |
| seed level (peak, vs pump) | −23.6 dB (−24.3 dB with the λ correction) | expt −25 dB, sim −50 dB |
| seed energy / noise energy in the MI band (±12 nm) | **+0.2 dB per seed** | — |
| seed / noise in the seed's own bin | +21 dB | — |
| γP0 | 50.6 /km | — |

The fitted model puts each seed at about the same energy as all the noise in the MI band. If the noise were at the paper's simulation level, the seeds would exceed it by ~20 dB and seeded MI would dominate. With the calibrated level, noise-seeded MI competes on equal terms and washes out seed-specific map structure. The spectrum of the calibrated noise sits inside the experimental ASE filter band, which is physically plausible: it is EDFA ASE, just much stronger than the simulation value.

### 4. Extrapolation split

`results_v4/extrap_split.npz/json`: cases with either seed above 1555.55 nm (the top 15% of 1551.3–1556.3 nm) are held out. That is 16,596 cases (27.7%), including 92 of the standard train cases, 30 of val and 55 of test. File only; nothing in v4 uses it.

### Verdict: "model maps carry too little seed information" — confirmed

- **Case to case,** the physics models' maps vary 16–25% as much as the data's (noise-corrected). The sigma cone reaches 48%, the MLP 40% at 300 cases and 60% at 2,989.
- **With φ2 alone changing,** the physics map responds about a third as strongly as the measured maps of nearest-neighbour cases.
- **A likely cause** is the calibrated noise budget: ~20–30 dB more input noise than the paper's simulation, and pump jitter at its 5% bound. That makes noise-seeded MI as strong as the seeds. P3(b) tests this directly.
- **A caveat:** the data itself has ~0.06 RMS of per-map variation that is not determined by the seeds. Part of the model's "flatness" may be the best compromise a noise-dominated model can make with that variability in the training targets.
- **The caveat checked (19:35).** An ideal RMSE predictor outputs the conditional mean, so its maps should vary less than the measured ones. Removing the ~0.062 irreducible part from the measured case-to-case std (0.097) leaves **0.075**. The best data-driven models, trained on all 59,700 cases, sit almost exactly there: LLᵀ 0.075–0.077, paper-style MLP 0.068–0.071. The physics model's 0.024 is about **3× too flat** even against this fair target. Every physics model has *negative* map skill: it is worse on maps than predicting the training-mean map (v2 ABC 0.1017 vs 0.0988).

## 19:14 P0b: surprise and entropy along the fibre (v2 ABC seed 0, 10 val cases)

- **Step-doubling surprise grows along the fibre.** In the MI band it is 5e-4 at 2.5 m, 1e-3 at 25–50 m, 2–3e-3 at 100–250 m, and peaks at 7e-3 near 300 m; the full field follows the same trend. So the early strong-pump region is *not* where steps are most costly. The splitting error is the dispersion–Kerr commutator, and it grows with the optical bandwidth: the field is narrowband early and broad after MI. This matches your note that the limit comes from how dispersion and Kerr interact. Adaptive spacing (P4) therefore puts larger steps early (~9.7 m) and smaller ones late (~4.4 m).
- **DEL residual profiles** at spacings 1, 2 and 4 Δz (relative |r|², MI band): totals 0.078, 0.070 and 0.068. They are smallest around 100 m (7e-3) and largest at 300 m (0.10–0.13). The coarse residuals are not larger than the fine one, so the trained network is about as consistent with the 2Δz and 4Δz midpoint Lagrangians as with the Δz one. The step-doubling profile and the 2-step DEL profile agree moderately: Spearman 0.64 along z.
- **Entropy** ½ log det(Σ + εI) of the MI-band fluctuations (1,024 shots, every 5th layer) is nearly flat up to layer ~55 (±10 nats), then grows steadily. dH/dz peaks at layers ~115–135, and H gains ~500 nats by the end. The flat early part is what Liouville's theorem predicts for Hamiltonian dynamics: linearised NLSE fluctuations conserve phase-space volume. The growth starts right where the learned branch begins (layer 51). The rerun queued for 19:3x checks this with the branches off and with nominal physics.
- **P6 regrowth layers** from the dH/dz peak: 122 and 132 (assumption 70).

**19:40 entropy rerun: branches off, and nominal physics.** Entropy gain relative to z = 0, in nats:

| | layer 30 | layer 60 | layer 90 | layer 120 | end |
|---|---|---|---|---|---|
| nominal physics (no learned corrections) | +124 | +225 | +256 | +271 | +282 |
| trained ABC, learned branches off | −5 | −11 | +43 | +137 | +220 |
| trained ABC as is | −5 | −1 | +106 | +291 | +497 |

- **What the measure tracks.** With the ε floor, this entropy effectively measures how far fluctuations are amplified above the floor. In linear Hamiltonian MI each amplified quadrature has a squeezed partner, so the true phase-space volume is conserved (Liouville). Once the squeezed partner falls below ε, the amplification shows up as entropy.
- **Nominal physics** amplifies from the first metres and saturates by layer ~60 (150 m). This is the "noise-driven MI saturates early" regime that v3 found with the LNA.
- **The trained model's own corrections** (free filters, dispersion and Kerr corrections) delay the onset of growth by ~60 layers.
- **The learned branches** (from layer 51) then more than double the late growth: +497 against +220 nats.
- **So the trained network reaches its output statistics by a different route than the physics.** It suppresses early growth and adds much of the variability late, through a non-Hamiltonian branch. That fits the flat, low-seed-information maps: late, generic, branch-made variability rather than seed-shaped MI.

## 19:43 P6 pre-check: regrowth makes the sigma cone *less* faithful to Monte Carlo (fixed BASE parameters)

GPU, v2 ABC seed 0. Map gap = RMSE between the deterministic sigma-cone map and 4,096-shot Monte Carlo on 10 val cases. ‖g‖ = gradient norm of loss + DEL on 3 batches of 4 training cases.

| variant | map gap | spectrum gap | ‖g‖ | variance kept at regrowth |
|---|---|---|---|---|
| control: fixed 65 paths (v3 sigma) | **0.038** | 0.022 | 3, 4, 12 | — |
| regrow at 122/132 (dH/dz peaks), carried diagonal | 0.096 | 0.068 | 193, 47, 195 | 37% / 45% |
| same, carry capped (gain 0.1–100, ≤ resolved) | 0.111 | 0.024 | 470, 187, 3.8e3 | 58% / 65% |
| same, no carry | 0.134 | 0.032 | 92, 9, 358 | 100% / 100% |
| regrow at 51/103, carried diagonal | 0.071 | 0.054 | 3e7, 2e6, 1e5 | 38% / 48% |
| same, capped | 0.085 | 0.037 | 4e4, 4e4, 1e6 | 59% / 66% |
| same, no carry | 0.097 | 0.041 | 2e4, 1e6, 5e4 | 100% / 100% |
| re-sigma-ize at 51/103, r kept at 32, capped | 0.056 | 0.044 | 105, 23, 18 | 54% / 54% |

- **Every regrowth variant is further from Monte Carlo than the plain cone,** including pure re-sigma-ization of the current paths with no carried variance (0.134).
  - After 100+ nonlinear layers the paths carry non-Gaussian structure that their mean and covariance do not capture. Resetting them to a Gaussian sigma set throws it away.
  - Growing r' (32 → 64 → 96) is worse than re-sigma-izing at r = 32, because positive-weight sigma points then sit at ±8–10σ.
- **Gradients grow by 1–6 orders of magnitude,** most of all when regrowth happens early (51/103), so that ±10σ points travel through 100 chaotic layers.
- **For P6 training I keep the brief's design,** with the discarded variance carried as a diagonal (the default variant). The trained comparison is still informative: can training compensate? Same batch (4) and step budget for all three P6 conditions.

## 19:22–19:43 P1: valid-by-construction LLᵀ network vs the paper-style MLP

Val, mean ± std over 3 seeds. The paper's numbers are on 3,000 validation cases with ~57k training cases. Train-mean predictor: spectrum 0.0846 / map 0.0988.

| model | 300 cases | 2,989 cases | 59,700 cases (all not in val/test) | valid maps |
|---|---|---|---|---|
| paper-style MLP (two 5-layer nets) | 0.0799 / 0.0965 (v2) | 0.0601 / 0.0863 (v2) | 0.0460 / **0.0710** | 0–4% |
| LLᵀ network, k = 32, mean-map start | 0.0766 / 0.1017 | 0.0599 / 0.0913 | 0.0464 / 0.0744 | **100%** |
| LLᵀ, random start (ablation) | 0.0782 / 0.1155 | — | — | 100% |

- **With all the data, both networks beat the paper's 8.1% map / 4.1% spectrum on our val set** (maps 7.1–7.4%; spectrum 4.6%, about the paper's level). Treat the comparison with care: our val has 100 cases, the paper's 3,000.
- **The LLᵀ network gives valid correlation matrices by construction.** The paper-style MLP almost never does: 0–4% of its predicted maps are positive semi-definite.
- **The LLᵀ network pays 0.003 map RMSE for validity at full data, and more at small data.**
  - A rank-32 factor cannot reproduce the sharp diagonal ridge exactly. Even the training-mean map loses 0.005 when reduced to rank 32.
  - It also overfits fastest at 300 cases (best val after only 50 steps).
  - Full-rank variants (k = 82) are queued as extras.
- **From random initialisation the LLᵀ network fails at 300 cases** (0.116, worse than the mean). Starting from the mean map fixes that.
- **Case-to-case variation of the full-data models** is std 0.068–0.077 against the 0.075 "fair" target (see P0). They are not over-smoothed.

## 19:47–20:10 P2: physics + learned correction δ

Base: v2 ABC seed 0, 1,024 shots. Raw physics val: spectrum 0.0695, map 0.1020. As the rank-32 factor L_phys (the brief's construction), the map is 0.1091; the truncation alone costs 0.007.

| μ | 300 cases: spec / map | 2,989 cases: spec / map |
|---|---|---|
| 0.01 | 0.0691 / 0.1093 | **0.0596 / 0.1022** |
| 0.1 | 0.0694 / 0.1090 | 0.0595 / 0.1043 |
| 1 | 0.0692 / 0.1092 | 0.0611 / 0.1069 |

- **At 300 cases the δ network learns nothing that transfers to val.** Its best val state is at or within 50 steps of the start, at every μ.
- **At 2,989 cases δ helps relative to its own base** (spectrum 0.0695 → 0.0596; map 0.1091 → 0.1022), and **smaller μ is always better**, i.e. the correction does best when free to overwrite the physics map.
- **It ends level with the raw physics map and far behind the purely data-driven networks at the same size:** LLᵀ 0.0913, paper-style MLP 0.0863. On spectra it ties them (LLᵀ 0.0599, MLP 0.0601).
- **Where δ acts** (`delta_map.png`, best 2,989-case model). Mostly it repairs the rank-32 artifact along the diagonal, which sits in the long-wavelength half of the window, pixels 0–40 = 1566–1561 nm. It also corrects the block next to the pump: pixels 60–81 = 1558.7–1556.1 nm labelled (+0.8 nm true). That block is where the physics map errs most (mean |error| up to 0.2), and where the spectrum correction is largest (pixels 55–80).
- **Reading:** at these data sizes the physics map is a worse starting point for a learned map correction than nothing (the mean map). This is consistent with P0: the physics maps carry little seed information, so a correction network has to rebuild it from the seed inputs anyway.

## 20:10–21:29 P3: regime fix (seed 0; seed 1 repeats running)

Init v2 ABC seed 0. 300 cases, 512 shots, batch 4, 2,400 steps each (~26 min). Fixed-reference DEL λ = 0.1 and γP0 prior. Val at 1,024 shots, best state by val.

| condition | best step | val spec | val map | map skill | input noise ASE / outside (dB photons per bin) | pump jitter | chaos | ‖g‖ median, > 1e3 | case-to-case map std ratio | φ2 sweep std |
|---|---|---|---|---|---|---|---|---|---|---|
| start (v2 ABC s0) | — | 0.0694 | 0.1030 | — | 42.5 / 36.2 | 4.5% | 3.0 | — | 0.30 | 0.020 |
| (a) control | 600 | 0.0705 | **0.1014** | **−0.053** | 41.6 / 35.9 | 4.5% | 3.31 | 4.95, 0% | 0.30 | 0.020 |
| (b) noise prior + 1% jitter cap | 2100 | **0.0689** | 0.1038 | −0.103 | **19.2 / 11.4** | 1.0% | 5.39 | 6.45, 0% | **0.47** | **0.031** |
| (c) (b) + seed power/phase splines | 1900 | 0.0694 | 0.1038 | −0.104 | 19.5 / 11.4 | 1.0% | 5.61 | 6.09, 0% | 0.44 | 0.031 |

- **The data hardly constrains the noise level.** The ±10 dB prior pulled the input noise 23 dB down, to the paper's simulation level (83 photons/bin in the ASE band), with no loss in spectrum fit (0.0689, the best of the three). Each seed now sits 20 dB above the MI-band noise instead of ~0 dB.
- **At physical noise the network is more physical and more seed-driven:**
  - chaos score 5.4–5.6 (the fibre is 4.9; the control is 3.3);
  - maps vary 47% as much as the data's from case to case (control 30%);
  - φ2 sensitivity is up 55%.
- **But val maps got worse,** 0.1038 vs 0.1014. The added seed-driven structure is not the measured structure, and all three conditions memorise the training maps (train map error 0.063–0.066 at the end vs 0.10 on val).
- **The seed corrections stayed tiny** (|power| ≤ 0.14 dB, |phase| ≤ 0.06 rad). The data gives no sign of seed power or phase miscalibration.
- **Memorisation is new with 512 shots.** v2's training with 256 shots never fitted the training maps (0.093–0.098). Monte Carlo noise in the loss was acting as a regulariser, the same mechanism as v3's noise-free sigma cone.
- **BASE decision:** neither (b) nor (c) beats the control on val map skill by ≥ 0.01 (they are 0.05 worse), so BASE stays v2 ABC seed 0. The P3 control run serves as P4(a) and P5(a).

### 22:48 P3 seed-1 repeats

| run | best step | val spec | val map | map skill | ‖g‖ median, > 1e3 | chaos | case-to-case ratio | φ2 sweep std | ASE noise at best state (dB) |
|---|---|---|---|---|---|---|---|---|---|
| (a) s0 / s1 | 600 / 300 | 0.0705 / 0.0681 | 0.1014 / 0.1019 | −0.053 / −0.063 | 4.9, 0% / 4.8, 0% | 3.31 / 3.27 | 0.30 / 0.29 | 0.020 / 0.020 | 41.6 / 41.8 |
| (b) s0 / s1 | 2100 / **100** | 0.0689 / 0.0731 | 0.1038 / 0.1045 | −0.103 / −0.119 | 6.4, 0% / **7.0e3, 56%** | 5.39 / 3.75 | 0.47 / 0.33 | 0.031 / 0.024 | 19.2 / 34.5 |
| (c) s0 / s1 | 1900 / 2200 | 0.0694 / 0.0695 | 0.1038 / 0.1043 | −0.104 / −0.115 | 6.1, 0% / 6.2, 0% | 5.61 / 5.39 | 0.44 / 0.49 | 0.031 / 0.033 | 19.5 / 18.9 |

- **Means over 2 seeds:** val map (a) 0.1017, (b) 0.1042, (c) 0.1041. BASE stays v2 ABC seed 0 (assumption 85).
- **The (b) seed-1 run blew up.**
  - Its gradient median rose from 5 (steps 0–200) to 40 (600–1000), then 1e5 (1000–1400), and to 1e8 by the end, with peaks of 8e11.
  - γP0 drifted to 53.6 /km against the prior, and the training spectrum error rose from 0.050 to 0.077.
  - Its best val state is from step 100, before the noise had come down (34.5 dB).
- **This is the v2 chaos–gradient link again, now triggered by physical noise.** At the paper's noise level the trained network's chaos score is 5.4–5.6 (control 3.3), above the fibre's 4.9. The v3 stability settings (fixed-reference DEL + γP0 prior), which kept every v3 run and every P3 control run calm, did not protect one of the four low-noise runs. Lower noise → more coherent, more chaotic MI → less stable training.

## 22:48–23:50 P4: adaptive layer spacing (1 seed each; BASE = v2 ABC seed 0)

A coarse layer = merged fine steps: dispersion and Kerr over the full Δz, plus the overlap-weighted free filters and branch log-factors of the fine layers it covers (assumption 80). 2,400 steps, 512 shots.

| condition | layers | step-0 val spec / map (no training) | val spec | val map | best step | chaos | ‖g‖ median, > 1e3 | s / step |
|---|---|---|---|---|---|---|---|---|
| (a) uniform = P3 control (2 seeds) | 154 | 0.0694 / 0.1030 | 0.0693 | 0.1014 / 0.1019 | 600 / 300 | 3.31 / 3.27 | 4.9, 0% | 0.61 |
| (b) uniform | 77 | 0.0698 / 0.1031 | 0.0696 | **0.1011** | 600 | 3.18 | 4.8, 0% | **0.46** |
| (c) adaptive (step-doubling surprise) | 77 | 0.0696 / 0.1030 | 0.0696 | 0.1025 | 1100 | 2.79 | 4.8, 0% | 0.50 |
| (d) learned spacing, init (c) | 77 | — | 0.0691 | 0.1020 | 100 | 3.08 | 4.8, 0% | 0.49 |

- **Halving the depth by merging layer pairs costs nothing,** even before retraining: step-0 val 0.1031 vs 0.1030. That is consistent with step-doubling differences of only 0.05–0.7%. After equal training, 77 uniform layers match 154 (0.1011 vs 0.1014–0.1019) at 25% less time per step. The time saving is modest because each coarse layer still evaluates every covered fine layer's branch.
- **Adaptive spacing does not beat uniform at 77 layers** (0.1025 vs 0.1011, one seed; the two control seeds differ by 0.0005). With 77 layers the uniform 5 m step is already well below where splitting error matters.
- **The adaptive grid** puts ~9.7 m steps early and ~4.3 m late (surprise peaks near 300 m).
- **The learned spacing moved resolution towards the early fibre, against the step-doubling profile.** Layers in the first 100 m, out of 77:

| training step | 100 (best val) | 600 | 1,300 | 2,400 |
|---|---|---|---|---|
| layers in z < 100 m | 14 | 25 | 38 | 44 |
| layers at 100–300 m | 40 | 32 | 24 | 20 |
| layers beyond 300 m | 23 | 20 | 15 | 13 |
| finest Δz (position) | 3.4 m (322 m) | 2.6 m (73 m) | 0.9 m (51 m) | 0.48 m (44 m) |
| coarsest Δz (position) | 8.8 m (4 m) | 8.3 m (4 m) | 10.0 m (207 m) | 11.4 m (240 m) |

  - **What this means.** Gradient descent on the data loss wants fine steps at 30–80 m, where the pump is strongest. That is your 19:27 intuition ("early on, the strong pump makes the Kerr effect fast ... still needs small steps"), and the opposite of the step-doubling profile, which is lowest there.
  - **Caveat 1:** the move did not improve val (best val stayed at step 100; 512-shot val map 0.1032 at step 100 vs 0.1036 at step 2,400).
  - **Caveat 2:** part of it may be the optimiser using finer early layers as extra control over the learned corrections, not splitting accuracy.
- **Chaos scores of the 77-layer models are 2.8–3.2,** against 3.3 for 154 layers, with equally calm gradients. Fewer layers compound slightly less chaos, as your note predicted, but at this noise level the control was already stable.
- **Extras X9/X10** (39 and 20 layers, queued) test how far the merge can go.

## 23:50–00:43 P5: multi-scale DEL (1 seed each)

| condition | weights λ_s | val spec | val map | chaos | ‖g‖ median, > 1e3 | relative DEL residual after training, spacing 1 / 2 / 4 |
|---|---|---|---|---|---|---|
| (a) single scale = P3 control | 0.1 at s = 1 | 0.0705 | 0.1014 | 3.31 | 4.9, 0% | 0.088 / 0.078 / 0.074 |
| (b) multi-scale | 0.1, 0.05, 0.025 at s = 1, 2, 4 | 0.0695 | 0.1023 | 2.95 | 4.9, 0% | **0.064 / 0.055 / 0.052** |
| (c) coarse only | 0.05, 0.025 at s = 2, 4 | **0.0683** | 0.1018 | 3.44 | 4.8, 0% | 0.191 / 0.113 / 0.097 |

- **Accuracy and stability are the same in all three** (val map 0.1014–0.1023). At the calibrated noise level the single-scale control is already stable, so there is no instability for the extra scales to cure.
- **Multi-scale DEL lowers the residual at every scale by ~30%,** and the chaos score is slightly lower (2.95 vs 3.31).
- **Where the residual lives** (`multiscale_del.png`). In every condition the residual is ~1e-2 over the first 128 m, then jumps about tenfold exactly at layer 51 (z = 128 m), where the learned branch starts. The DEL penalty is mostly fighting the non-Hamiltonian branch, not the physics layers. That matches the P0b entropy result (the branch more than doubles the late entropy growth).
- **Coarse-only DEL lets the fine-scale residual double** (0.088 → 0.191), and its own coarse residuals end higher than in (b). The coarse midpoint Lagrangian does not constrain fine-scale structure, which matches your note: a coarse step needs its own *learned* effective Lagrangian, not the fine-step formula at 2Δz or 4Δz.

## 00:43–01:54 P6: entropy-guided branching in the sigma cone (1 seed each; BASE = v2 ABC seed 0)

v3 sigma setup: switch at layer 11, 32 directions, 65 paths, κ = 1 weights, per-path DEL λ = 0.1, fixed-reference γP0. All three conditions use batch 4 and 1,500 steps. The peak memory column is the maximum over the whole run, including the 4,096-shot fidelity check.

| condition | paths | det. val spec / map | same params, 1,024 MC shots | map gap to 4,096-shot MC, untrained → trained | ‖g‖ median, > 1e3 | chaos | best step | s / step | peak GPU memory |
|---|---|---|---|---|---|---|---|---|---|
| (a) fixed 65 paths | 65 | 0.0705 / **0.1056** | 0.0695 / **0.1027** | **0.038 → 0.028** | 5.3, 0% | 3.04 | 100 | 0.71 | 4.6 GB |
| (b) regrow at dH/dz peaks (122, 132) | 65 → 129 → 193 | 0.0698 / 0.1062 | 0.0764 / 0.1189 | 0.096 → 0.044 | 5.3, 0.3% (max 7e3) | **1.17** | 1500 | 0.86 | 3.6 GB |
| (c) regrow at 1/3, 2/3 depth (51, 103) | 65 → 129 → 193 | 0.0791 / 0.1086 | 0.0862 / 0.1069 | 0.071 → 0.042 | **7.8e5, 84% of finite steps; 1,142 of 1,500 steps non-finite and skipped** (max 2e19) | 2.52 | 50 | 0.78 | 3.8 GB |

- **Entropy-guided regrowth does not beat the fixed cone.**
  - On its own deterministic output, (b) ties the control (0.1062 vs 0.1056).
  - The same parameters run with ordinary Monte Carlo are much worse: 0.1189, against 0.1027 for the control.
  - Training "fixed" the fidelity gap (0.096 → 0.044) mainly by making the network far less chaotic (chaos 1.17, well below the fibre's 4.9). That makes the re-sigma-ized Gaussian statistics self-consistent, but the stochastic output of the network moves away from the data.
- **Entropy guidance does beat the naive schedule.** Regrowing early at 1/3 and 2/3 of depth sends ±10σ points through 100 chaotic layers:
  - gradients explode: 1,142 of 1,500 steps are non-finite and skipped, and 84% of the rest are above 1e3;
  - the best val state comes at step 50;
  - it is worse on every metric.
  Regrowing late, where dH/dz peaks, keeps gradients mostly calm.
- **The plain cone also improves its own fidelity with training** (0.038 → 0.028) while keeping chaos near 3. That is a better route to a faithful deterministic forward than adding paths.
- **Why regrowth fails** (19:43 pre-check). Re-sigma-izing mid-network replaces non-Gaussian path statistics with a Gaussian reset. Growing r' forces positive-weight points out to ±√r'·σ. Both errors are larger than the variance that the extra directions recover.

## 02:00 housekeeping

- **`src/v4_analyze.py` was truncated to 0 bytes at 01:58.** An in-place patch wrote with Windows' default cp1252 encoding and failed on a "ᵀ" character after the file had been opened for writing. I rebuilt it from the full sequence of edits (all tables and figures regenerate identically) and now write files with explicit UTF-8. No results or other scripts were affected; all other v4 scripts were checked intact.
- **P6 second seeds were dropped** to keep time for the single final test evaluation (assumption 89).

## 03:47–05:02 physics extras (1 seed each; assumptions 86, 87)

| run | change | untrained val spec / map | val spec | val map | best step | ‖g‖ median, > 1e3 | chaos | s / step |
|---|---|---|---|---|---|---|---|---|
| X7 | physical noise, 2,989 cases | — | 0.0714 | 0.1025 | 100 | 1.2e3, 51% | 4.77 | 0.60 |
| X8 | physical noise, branch frozen | — | 0.0696 | 0.1040 | 2100 | 5.2, 0% | 5.07 | 0.47 |
| X9 | 39 uniform merged layers | 0.0712 / 0.1035 | 0.0696 | 0.1021 | 100 | 4.9, 0% | 3.09 | 0.37 |
| X10 | 20 uniform merged layers | 0.0753 / 0.1044 | 0.0695 | 0.1022 | 1400 | 4.7, 0% | 2.88 | 0.30 |

- **X7 blew up like P3(b) seed 1** (γP0 → 53.8, gradients 1e7). Across v4, 2 of 5 physical-noise runs with a trainable branch blew up, and none of the Monte Carlo runs at the calibrated noise.
- **X8: freezing the branch removes memorisation** (train map stays 0.098) and keeps training stable at physical noise (chaos 5.07 ≈ the fibre's 4.9). Val maps are unchanged (0.104).
- **X9/X10: 39 and even 20 merged layers match 154 after retraining.** Untrained, the merge costs a little (spectrum 0.0712 and 0.0753 vs 0.0694). Retraining recovers it fully, at 1.6× and 2× the speed.

## 01:54–03:48 data-driven extras (3 seeds each; val spectrum / map)

| | 300 | 2,989 | 59,700 |
|---|---|---|---|
| LLᵀ + symmetry | 0.0687 / 0.0964 | 0.0556 / 0.0856 | 0.0457 / 0.0708 |
| LLᵀ k = 82 | 0.0761 / 0.0995 | 0.0586 / 0.0876 | 0.0462 / 0.0703 |
| LLᵀ k = 82 + symmetry | 0.0692 / 0.0955 | — | 0.0457 / 0.0702 |
| LLᵀ + case index | — | — | 0.0396 / 0.0708 |
| LLᵀ k = 82 + symmetry + case index | — | 0.0536 / 0.0846 | **0.0376 / 0.0641** (ensemble 0.0358 / 0.0617) |
| paper-style MLP + symmetry | 0.0745 / 0.0945 (0% valid) | — | — |

The ensemble 0.0617 is slightly below my rough 0.062 "irreducible" estimate (assumption 81). That estimate was from pairs with small but nonzero input differences, so it overstates the true floor.

## 05:02–06:05 P4 second seeds

| condition | val map s0 / s1 (mean) | val spec mean | chaos s0 / s1 |
|---|---|---|---|
| (a) 154 uniform (P3a) | 0.1014 / 0.1019 (0.1017) | 0.0693 | 3.31 / 3.27 |
| (b) 77 uniform | 0.1011 / 0.1020 (0.1016) | 0.0694 | 3.18 / 3.10 |
| (c) 77 adaptive | 0.1025 / 0.1028 (0.1027) | 0.0696 | 2.79 / 2.85 |
| (d) 77 learned | 0.1020 / 0.1020 (0.1020) | 0.0695 | 3.08 / 3.29 |

- **Adaptive spacing is slightly but consistently worse than uniform** (+0.001 over 2 seeds).
- **The learned spacing's move towards the early fibre reproduced in seed 1:** 39 layers below 100 m, finest step 0.69 m at 49 m, coarsest 12.9 m at 222 m.
- **FINAL test scoring started at 06:04:51** (queue job 120).

## 06:04–06:11 FINAL: test scored once

- **Scoring:** `src/v4_final.py`, queue job 120, after all training. 121 models on the 200 test cases; physics models at 1,024 shots (noise seed 2025); sigma models deterministic and with 1,024-shot Monte Carlo. The code was dry-run on val (8 shots, 4 cases, scratch output) before, so test labels were read exactly once.
- **Results:** test agrees with val in every ranking. Key numbers are in `SUMMARY_v4.md`, everything in `metrics_v4.md`.
- **Best valid-map models on test** (spectrum / map):
  - 300 cases, LLᵀ k = 82 + symmetry: 0.0679 / 0.0913.
  - 2,989 cases, LLᵀ + symmetry: 0.0577 / 0.0803.
  - 59,700 cases, LLᵀ k = 82 + symmetry: 0.0491 / 0.0674.
  - With the case index: 0.0382 / 0.0602, and the ensemble 0.0361 / 0.0576.
- **Physics models on test** all have negative map skill (−0.06 to −0.17); the best physics spectrum is 0.0682 (v2 ABC).
- **Queue runner stopped at 06:11.** Keep-awake released after the write-up.
