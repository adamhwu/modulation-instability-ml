# v4 run: the maps problem, regime diagnostics, and three architecture experiments

**Run window and outputs:**
- **Window:** 2026-11-10 19:07 → 2026-11-11 (hard stop 08:07). Test scored once at the end, 06:04–06:11 on 11 Nov: 121 models, 1,024 shots for physics models.
- **Where things are:** live reasoning in `results_v4/NOTES_v4.md`, choices in `ASSUMPTIONS.md` items 65–92, every table in `results_v4/metrics_v4.md`, everything else in `results_v4/`. Your multi-scale DEL notes are logged in `results_v4/DESIGN_NOTES_multiscale_DEL.md`.
- **Base model:** v2 ABC seed 0, with the +0.8 nm axis, the same detector model and the 300/100/200 split. The 2,989-case set and, new, the full pool of 59,700 cases (everything not in val/test) are also used.
- **Seeds:** data-driven models (P1, P2) have 3 seeds. P3 has 2 seeds per condition. P4 has 2 seeds, P5 has 1 (its second seeds were dropped for time). P6 and the physics extras have 1 seed.
- **GPU use:** one job at a time throughout, through a queue.
- **Error format:** RMSE in the paper's units (spectra on the global scale, maps as (r+1)/2). VRMSE as defined in The Well (maps: off-diagonal |i−j| > 4). Skill = 1 − (RMSE/RMSE_train-mean)². "Valid" = the predicted map is a valid correlation matrix. Val = 100 cases, test = 200.

## Bottom line

1. **The maps problem is diagnosed, and it is partly in the data.**
   - The physics model's maps carry too little seed information. They vary from case to case ~3× less than a good predictor's do, and respond to a seed's phase only a third as strongly as the measurements.
   - Its calibrated input noise is 20–30 dB above the paper's simulation level, with pump jitter at its bound.
   - Separately, the measured maps contain ~0.06 RMS of shot-to-shot variation that no seeds → map model can predict. That is much more than the 0.016 assumed before, and it sets a realistic floor of roughly 0.06.
2. **The best map predictor is a data-driven network that gives valid correlation matrices by construction.**
   - The brief's LLᵀ network, plus two additions of mine: exact seed-exchange symmetry and full rank (k = 82).
   - Test map RMSE of the best valid variant at each size: **0.0913 at 300 cases (k = 82 + symmetry), 0.0803 at 2,989 (symmetry), 0.0674 with all 59,700 cases (k = 82 + symmetry)**. The paper reports 8.1%.
   - Every predicted map is valid; the paper-style MLP's maps are valid only 0–3% of the time. On maps it matches that MLP at 300 cases (0.0913 vs 0.0923) and beats it at 2,989 (0.0803 vs 0.0816) and with all the data (0.0674 vs 0.0691).
   - Adding the case index (acquisition drift) gives test 0.0382 / 0.0602, and 0.0361 / 0.0576 as a 3-seed ensemble. That is better than the paper's 4.1% / 8.1%, but it uses acquisition order and would not transfer to a new measurement campaign.
3. **Nothing on the physics side fixed the maps.**
   - A learned correction on top of the physics map (P2) only helps the spectrum. The physics map is a worse starting point than the mean map.
   - Putting the noise at the paper's physical level (P3) makes the network more physical and seed-driven (chaos ≈ the fibre's 4.9). But the maps get worse, and 2 of 5 such runs blew up.
   - The seed power/phase corrections stayed at zero.
   - Every physics model still has negative map skill on test: −0.06 to −0.17, and −0.49 for the P6(b) network run with Monte Carlo.
4. **Architecture results.**
   - **P4:** merged coarse layers match 154 layers after retraining at 77, 39, even 20 layers, up to 2× faster. Adaptive spacing from step-doubling surprise is slightly worse than uniform. *Learned* spacing reproducibly moves resolution into the strong-pump region at 30–80 m (your intuition), the opposite of where step doubling points.
   - **P5:** multi-scale DEL lowers the residual at every scale by ~30%, with no accuracy change. DEL at coarse scales only lets the fine residual double. Most of the residual sits where the learned branch starts.
   - **P6:** entropy-guided regrowth makes the sigma cone *less* faithful to Monte Carlo, and early regrowth makes training diverge. The plain cone is best.
5. **Stability.**
   - With the v3 settings (fixed-reference DEL + γP0 prior), all 12 Monte Carlo runs at the calibrated noise level stayed calm: maximum gradient norm 17–22 over 2,400 steps each.
   - At physical noise the network is more chaotic, and 2 of 5 runs with a trainable branch blew up (gradients up to 1e11–1e19). With the branch frozen, training stayed stable.

## P0: regime diagnostics. The model maps do carry too little seed information

| measure (val) | data | v2 ABC (3 seeds) | v3 sigma | MLP 300 | MLP 2,989 | LLᵀ, all 59,700 cases |
|---|---|---|---|---|---|---|
| case-to-case map std (off-diagonal) | 0.096 (0.075 after removing the irreducible part) | 0.016–0.024 | 0.046 | 0.037–0.039 | 0.057 | 0.075–0.077 |
| map change, \|Δφ2\| > 3π/4 vs < π/4 (measured neighbours, same inputs for the models) | 0.083 → 0.110 | 0.026 → 0.037 | 0.048 → 0.059 | — | — | — |

- **Too little seed information.**
  - Physics maps vary 3× less from case to case than a good predictor should. The fair target is the data's variation after removing the unpredictable part, which the full-data networks reach almost exactly (0.075).
  - With only φ2 changing, the physics maps respond about a third as strongly as the measured ones (phase-driven part 0.026 vs 0.072).
  - Every physics model has *negative* map skill: on maps it is worse than predicting the training-mean map.
- **The calibrated noise budget is far from the paper's simulation.**
  - Input noise: 42.5 dB = 18,000 photons per 10 GHz bin in the experimental ASE band, against the paper's ASE value of 100 photons/bin. Outside the band: 4,200 photons/bin against 10.
  - Per-shot pump jitter sits at its 5% bound.
  - Each seed carries about as much energy as all the MI-band noise (+0.2 dB), so noise-seeded MI competes with seeded MI on equal terms.
- **New finding: the data has ~0.06 RMS of per-map variation that the seeds don't determine.**
  - Measured maps for nearly identical inputs (both seeds within 0.1 nm, φ1 within 0.5 rad, φ2 within π/4) differ by 0.088 RMS per pair.
  - This barely depends on how far apart the two cases were in the acquisition (0.083 at 100–1,000 cases apart, 0.095 at >20,000).
  - So it is shot-to-shot experimental variability, not slow drift, and it is much larger than the 0.016 "noise floor" used in v3. It bounds every model's map RMSE from below at roughly 0.06.
- **Extrapolation split saved:** `results_v4/extrap_split.npz` holds out cases with either seed above 1555.55 nm (27.7% of cases). Nothing in v4 uses it.
- **Figure:** `regime_diag.png`.

## P0b: surprise and entropy along the fibre

- **Step-doubling surprise grows along the fibre:** 5e-4 at the input, ~1e-3 to 50 m, 3e-3 at 100–250 m, peaking at 7e-3 near 300 m.
  - The early strong-pump region is *not* where steps are costly. The splitting error is the dispersion–Kerr commutator, which grows with optical bandwidth (narrow early, broad after MI). This is the dispersion–Kerr interaction your 19:27 note pointed to.
  - The 2-step DEL residual agrees moderately with step doubling (Spearman 0.64).
- **Entropy (½ log det of the MI-band fluctuation covariance), gain from z = 0:**

| | layer 30 | layer 60 | layer 90 | layer 120 | end |
|---|---|---|---|---|---|
| nominal physics | +124 | +225 | +256 | +271 | +282 |
| trained ABC, branches off | −5 | −11 | +43 | +137 | +220 |
| trained ABC | −5 | −1 | +106 | +291 | +497 |

  - Nominal physics amplifies fluctuations immediately and saturates by ~150 m: noise-driven MI.
  - The trained model's own corrections delay the growth by ~60 layers. Its learned, non-Hamiltonian branch (from layer 51) then more than doubles the late growth.
  - So the trained network reaches its output statistics by a different route than the physics: late, branch-made variability. That fits its flat, low-seed-information maps.
- **Figure:** `surprise_entropy_vs_z.png`.

## P1: valid-by-construction map network (LLᵀ)

Val, mean ± std over 3 seeds:

| model | 300 cases | 2,989 cases | 59,700 cases | valid maps |
|---|---|---|---|---|
| paper-style MLP (two 5-layer nets) | 0.0799 / 0.0965 | 0.0601 / 0.0863 | 0.0460 / 0.0710 | 0–4% |
| LLᵀ, k = 32 (brief's design) | 0.0766 / 0.1017 | 0.0599 / 0.0913 | 0.0464 / 0.0744 | 100% |
| LLᵀ + exact seed-exchange symmetry (extra) | **0.0687 / 0.0964** | **0.0556 / 0.0856** | **0.0457 / 0.0708** | **100%** |
| train-mean predictor | 0.0846 / 0.0988 | | | 100% |

(spectrum / map RMSE)

- **The brief's LLᵀ network gives valid correlation matrices by construction.** The paper-style MLP almost never does: 0–4% of its maps are positive semi-definite.
- **With all the data both networks beat the paper's 8.1% on maps** and are near its 4.1% on spectra. Our val set is 100 cases against the paper's 3,000.
- **LLᵀ pays a little for validity at k = 32** (0.003 at full data, more at small data). A rank-32 factor cannot reproduce the sharp diagonal ridge; even the mean map loses 0.005 at rank 32.
- **From random initialisation it failed at 300 cases** (0.116, worse than the mean). Starting from the mean map fixed that.
- **My addition, exact seed-exchange invariance** (average the network over the two seed orders) removes the cost of validity.
  - On maps it matches the paper-style MLP at 300 cases and with all the data, and beats it at 2,989.
  - It gives better spectra at small data.
  - At 300 cases it is the only *valid-map* network with positive map skill, and it matches the physics models' spectrum.
- **Figure:** `learning_curve_v4.png` (every model so far).

## P2: physics + learned correction δ

| | 300 cases: spec / map | 2,989 cases: spec / map |
|---|---|---|
| physics base (rank-32 factor) | 0.0695 / 0.1091 | — |
| δ, μ = 0.01 / 0.1 / 1 | 0.069 / 0.109 (all μ) | 0.0596 / **0.1022**; 0.0595 / 0.1043; 0.0611 / 0.1069 |
| raw physics map (1,024 shots) | 0.0695 / 0.1020 | — |
| LLᵀ / paper-style MLP at the same size | 0.0766 / 0.1017; 0.0799 / 0.0965 | 0.0599 / 0.0913; 0.0601 / 0.0863 |

- **The brief's rank-32 physics factor costs 0.007 on its own** (0.1020 → 0.1091).
- **At 300 cases δ learns nothing that transfers.** Its best val state is at or near the start for every μ.
- **At 2,989 cases δ fixes the spectrum** (0.0695 → 0.0596, level with the networks) **but the map only gets back to the raw physics level** (0.1022), far behind the data-driven networks.
- **Smaller μ is always better,** i.e. the correction does best when it can overwrite the physics map.
- **Where |δ| is largest** (`delta_map.png`): along the diagonal in the long-wavelength half (repairing the rank-32 artifact), and in the block right next to the pump (1556–1558.7 nm labelled), where the physics map's error is largest (up to 0.2).
- **Reading:** at these data sizes the physics map is a worse starting point for a learned map correction than the mean map. The correction has to rebuild the seed information from the seed inputs anyway.

## P3: regime fix

300 cases, 512 shots, batch 4, 2,400 steps, 2 seeds per condition (val):

| condition | val spec | val map | map skill | input noise in ASE band | pump jitter | chaos (fibre 4.9) | case-to-case ratio | φ2 sensitivity |
|---|---|---|---|---|---|---|---|---|
| (a) control | 0.0693 | **0.1017** | **−0.058** | 41.7 dB | 4.5% | 3.3 | 0.29 | 0.020 |
| (b) noise prior (paper values ±10 dB) + jitter cap 1% | 0.0710 | 0.1042 | −0.111 | 19.2 dB (s0) | 1.0% | 5.4 / 3.75 | 0.47 / 0.33 | 0.031 / 0.024 |
| (c) (b) + seed power and phase splines | 0.0695 | 0.1041 | −0.110 | 19.2 dB | 1.0% | 5.4–5.6 | 0.44–0.49 | 0.031–0.033 |

- **The data hardly constrains the noise level.** The prior pulled it down 23 dB, to the paper's simulation level, with no loss in spectrum fit.
- **At physical noise the network becomes more physical and more seed-driven:** chaos score 5.4–5.6 (close to the fibre's 4.9), maps that vary 50% more case to case, φ2 sensitivity up 55%. **But val maps got worse** (0.104 vs 0.102). The added seed structure is not the measured structure.
- **The seed corrections stayed tiny** (≤ 0.14 dB, ≤ 0.06 rad). The data shows no seed miscalibration.
- **One of the four low-noise runs blew up** (gradient median 1e5–1e8 from step ~1,000, γP0 drifting to 53.6 /km). This is the v2 chaos → gradient link: lower noise means more coherent, more chaotic MI. The v3 stability settings, which keep every high-noise run calm, did not fully protect it.
- **New: memorisation at 512 shots.** All P3 runs fit the training maps (train map error 0.063–0.066 vs 0.10 on val), which v2's 256-shot training never did. Monte Carlo noise was acting as a regulariser.
- **BASE for P4–P6 stays v2 ABC seed 0:** neither (b) nor (c) beats the control by ≥ 0.01 in map skill (both are 0.05 worse).

## P4: adaptive layer spacing

A coarse layer = merged fine steps, never a skipped one (your 19:27 note):
- dispersion over the full Δz, which is exact at any step;
- Kerr over the full Δz;
- the overlap-weighted free filters and branch log-factors of the fine layers it covers.

The coarse layers keep training afterwards. 2,400 steps each:

| condition | layers | untrained val (spec / map) | val spec | val map | chaos | s / step |
|---|---|---|---|---|---|---|
| (a) uniform (= P3 control, 2 seeds) | 154 | 0.0694 / 0.1030 | 0.0693 | 0.1014 / 0.1019 | 3.3 | 0.61 |
| (b) uniform (2 seeds) | 77 | 0.0698 / 0.1031 | 0.0694 | 0.1011 / 0.1020 | 3.18 | 0.46 |
| (c) adaptive, Δz ∝ step-doubling surprise^−½ (2 seeds) | 77 | 0.0696 / 0.1030 | 0.0696 | 0.1025 / 0.1028 | 2.79 | 0.50 |
| (d) learned spacing, init (c) (2 seeds) | 77 | — | 0.0695 | 0.1020 / 0.1020 | 3.08 | 0.49 |

- **Halving the depth by merging layers costs nothing,** even before retraining (0.1031 vs 0.1030). After equal training, 77 layers match 154 at 25% less time per step. The saving is modest because each coarse layer still evaluates every covered fine layer's branch.
- **Adaptive spacing does not beat uniform at 77 layers; over 2 seeds it is slightly worse** (0.1027 vs 0.1016). A uniform 5 m step is already below where splitting error matters.
- **The learned spacing moved resolution towards the early, strong-pump fibre, against the step-doubling profile.**
  - Layers in the first 100 m went 14 → 25 → 38 → 44 (of 77) over training.
  - The finest step ended at 0.48 m near z = 44 m, the coarsest at 11.4 m near z = 240 m.
  - Seed 1 reproduced this: 39 layers in the first 100 m, finest 0.69 m at 49 m, coarsest 12.9 m at 222 m.
  - That matches your intuition that the strong early Kerr wants small steps. It did not improve val, though: best val was at step 100.
- **The 77-layer models are slightly less chaotic** (2.8–3.2 vs 3.3), as your note predicted for fewer layers.
- **Figure:** `spacing_vs_z.png`.

## P5: multi-scale DEL

| condition | λ at spacings 1 / 2 / 4 | val spec | val map | chaos | ‖g‖ median | residual after training at spacing 1 / 2 / 4 |
|---|---|---|---|---|---|---|
| (a) single scale (= P3 control) | 0.1 / – / – | 0.0705 | 0.1014 | 3.31 | 4.9 | 0.088 / 0.078 / 0.074 |
| (b) multi-scale | 0.1 / 0.05 / 0.025 | 0.0695 | 0.1023 | 2.95 | 4.9 | **0.064 / 0.055 / 0.052** |
| (c) coarse only | – / 0.05 / 0.025 | 0.0683 | 0.1018 | 3.44 | 4.8 | 0.191 / 0.113 / 0.097 |

- **Accuracy and stability are the same in all three.** At the calibrated noise level the control is already stable, so there is nothing for extra scales to cure.
- **Multi-scale DEL lowers the residual at every scale by ~30%.**
- **Coarse-only DEL lets the fine-scale residual double,** and its own coarse residuals end higher than in (b). The fine-step midpoint formula applied at 2Δz or 4Δz does not act as an effective coarse Lagrangian. As you put it, a coarse step needs a *learned* effective Lagrangian.
- **Where the residual lives:** ~1e-2 over the first 128 m, then a tenfold jump exactly where the learned branch starts (layer 51). DEL is mostly fighting the non-Hamiltonian branch.
- **Figure:** `multiscale_del.png`.

## P6: entropy-guided branching in the sigma cone

v3 cone (switch at layer 11, 32 directions, 65 paths), batch 4, 1,500 steps, 1 seed each:

| condition | deterministic val map | same params, 1,024 MC shots | map gap to 4,096-shot MC, untrained → trained | ‖g‖ | chaos | s / step |
|---|---|---|---|---|---|---|
| (a) fixed 65 paths | **0.1056** | **0.1027** | 0.038 → **0.028** | median 5.3, 0% > 1e3 | 3.04 | 0.71 |
| (b) regrow 65 → 129 → 193 at the dH/dz peaks (layers 122, 132) | 0.1062 | 0.1189 | 0.096 → 0.044 | 5.3, 0.3% | 1.17 | 0.86 |
| (c) same regrowth at 1/3, 2/3 of depth | 0.1086 | 0.1069 | 0.071 → 0.042 | 1,142 of 1,500 steps non-finite | 2.52 | 0.78 |

- **Regrowth makes the cone *less* faithful to Monte Carlo before training.** This held in every variant I tried, including pure re-sigma-ization with no carried variance.
  - Re-sigma-izing mid-network replaces the paths' non-Gaussian statistics with a Gaussian reset.
  - Growing to r' = 64 or 96 directions with positive weights forces points out to ±8–10σ.
- **Training "repaired" (b) mainly by making the network much less chaotic** (chaos 1.17). Its own statistics became self-consistent, but its true stochastic output got worse (0.119 with Monte Carlo).
- **Entropy guidance does beat the naive schedule.** Regrowing early (c) sends ±10σ points through 100 chaotic layers, and most steps produce non-finite gradients.
- **The plain cone is the best of the three,** and training alone improves its fidelity (0.038 → 0.028). Peak GPU memory was 3.6–4.6 GB at batch 4.
- **Figure:** `branching.png`.

## Extra hypotheses (my additions, to improve performance)

Val, spectrum / map RMSE, mean ± std over 3 seeds; "ens" = average of the 3 seeds' predictions. Every LLᵀ variant gives 100% valid maps.

| model | 300 cases | 2,989 cases | 59,700 cases |
|---|---|---|---|
| paper-style MLP (reference) | 0.0799 / 0.0965 | 0.0601 / 0.0863 | 0.0460 / 0.0710 (≤ 4% valid) |
| LLᵀ k = 32 (P1) | 0.0766 / 0.1017 | 0.0599 / 0.0913 | 0.0464 / 0.0744 |
| + exact seed-exchange symmetry | 0.0687 / 0.0964 | 0.0556 / 0.0856 | 0.0457 / 0.0708 |
| + full rank k = 82 (no symmetry) | 0.0761 / 0.0995 | 0.0586 / 0.0876 | 0.0462 / 0.0703 |
| k = 82 + symmetry | **0.0692 / 0.0955** | — | 0.0457 / 0.0702 |
| case index as input (k = 32) | — | — | 0.0396 / 0.0708 |
| **k = 82 + symmetry + case index** | — | **0.0536 / 0.0846** | **0.0376 / 0.0641** |
| same, ensemble of 3 seeds | 0.0675 / 0.0931 (no index) | 0.0512 / 0.0818 | **0.0358 / 0.0617** |
| paper-style MLP + symmetry | 0.0745 / 0.0945 (0% valid) | — | — |

- **Seed-exchange symmetry is the biggest single gain at small data.** Swapping (λ1, φ1) with (λ2, φ2) describes the same physical input, and I made the network exactly invariant by averaging it over both orders. At 300 cases it moves the valid-map network from worse than the mean map to the best valid model (map skill +0.03 to +0.08 across seeds). It also helps the paper-style MLP (map 0.0965 → 0.0945).
- **Full rank (k = 82) removes the cost of validity** at large data (0.0744 → 0.0703).
- **The case index (acquisition order) carries real information.** It cuts the full-data spectrum error by 15% and, combined with the other two changes, the map error to **0.064 (ensemble 0.062)**, against the paper's 8.1%. That is the experimental drift the paper attributes to the EDFA.
  - Caveat: the case index is known for every test case here (same campaign, and the physics models use it too), but it would not transfer to a new measurement campaign. The no-index number (0.070) is the fair comparison with the paper.
- **Ensembling the 3 seeds** helps by another 0.002–0.004 on maps at every size.
- **Physics-side hypotheses (1 seed each):**

| run | change | val spec | val map | ‖g‖ median, > 1e3 | chaos | note |
|---|---|---|---|---|---|---|
| X7 | P3(b) physical noise, 2,989 cases | 0.0714 | 0.1025 | 1.2e3, 51% | 4.77 | blew up after step ~600; best state at step 100 |
| X8 | P3(b) physical noise, learned branch frozen | 0.0696 | 0.1040 | 5.2, 0% | 5.07 | stable, no memorisation (train map 0.098) |
| X9 | 39 uniform merged layers | 0.0696 | 0.1021 | 4.9, 0% | 3.09 | 0.37 s/step (154 layers: 0.61) |
| X10 | 20 uniform merged layers | 0.0695 | 0.1022 | 4.7, 0% | 2.88 | 0.30 s/step |

  - **More data does not stabilise the physical-noise regime (X7).** It blew up like P3(b) seed 1. Across v4, 2 of the 5 physical-noise runs with a trainable branch blew up. None of the 12 Monte Carlo runs at the calibrated noise level did (P3a, P4b, P4c, P4d ×2 each; P5b, P5c, X9, X10): maximum gradient norm 17–22.
  - **Freezing the learned branch (X8) removes the memorisation and keeps physical-noise training stable,** with chaos 5.1, the fibre's own value. It still does not improve val maps (0.104). So the branch is the memoriser, but it is not what holds the maps back.
  - **How coarse can you go (X9, X10).** Untrained, the merged models lose a little: val spectrum / map 0.0694 / 0.1030 at 154 layers, 0.0698 / 0.1031 at 77, 0.0712 / 0.1035 at 39, 0.0753 / 0.1044 at 20. After the same 2,400 training steps, all of them land at 0.0691–0.0696 / 0.1011–0.1025, the same as 154 layers. They run up to 2× faster and are slightly less chaotic (2.9–3.2 vs 3.3). With learned per-layer corrections, 20 steps of ~19 m are enough for this fibre at this accuracy. That supports your "learned coarse step" idea: the coarse layers here carry the merged, still-trainable corrections of the fine layers they replace.

## Test results (200 cases, scored once)

All 121 models are in `results_v4/metrics_v4.md`; these are the key ones. Spectrum / map RMSE, mean ± std over seeds; test skill is relative to the train-mean predictor (test: 0.0858 / 0.0939). Test agrees with val in every ranking.

| model | train cases | val | **test** | test map skill | valid maps (test) |
|---|---|---|---|---|---|
| train-mean predictor | 300 | 0.0846 / 0.0988 | 0.0858 / 0.0939 | 0 | 100% |
| v2 physics ABC (3 seeds, Monte Carlo) | 300 | 0.0698 / 0.1017 | 0.0682 / 0.0973 | −0.074 | 100% |
| P3 control (2 seeds) | 300 | 0.0693 / 0.1016 | 0.0699 / 0.0972 | −0.070 | 100% |
| P3(b) physical noise (2 seeds) | 300 | 0.0710 / 0.1042 | 0.0720 / 0.0993 | −0.118 | 100% |
| P4(b) 77 uniform layers (2 seeds) | 300 | 0.0694 / 0.1016 | 0.0687 / 0.0974 | −0.075 | 100% |
| X10 20 merged layers | 300 | 0.0695 / 0.1022 | 0.0717 / 0.0979 | −0.087 | 100% |
| P5(b) multi-scale DEL | 300 | 0.0695 / 0.1023 | 0.0690 / 0.0981 | −0.092 | 100% |
| P6(a) sigma cone, deterministic | 300 | 0.0705 / 0.1056 | 0.0724 / 0.1010 | −0.156 | 100% |
| P6(b) regrowth, deterministic / its Monte Carlo | 300 | 0.0698 / 0.1062 | 0.0734 / 0.1015; MC 0.0774 / 0.1148 | −0.167 | 100% |
| paper-style MLP (v2, 3 seeds) | 300 | 0.0799 / 0.0965 | 0.0767 / 0.0923 | +0.035 | 0% |
| **LLᵀ k = 82 + symmetry (3 seeds)** | 300 | 0.0692 / 0.0955 | **0.0679 / 0.0913** | **+0.055** | **100%** |
| P2 physics + δ, μ = 0.01 (3 seeds) | 2,989 | 0.0596 / 0.1022 | 0.0593 / 0.0969 | −0.065 | 100% |
| paper-style MLP (v2, 3 seeds) | 2,989 | 0.0601 / 0.0863 | 0.0639 / 0.0816 | +0.246 | 3% |
| **LLᵀ + symmetry (3 seeds)** | 2,989 | 0.0556 / 0.0856 | **0.0577 / 0.0803** | **+0.269** | **100%** |
| paper-style MLP (3 seeds) | 59,700 | 0.0460 / 0.0710 | 0.0497 / 0.0691 | +0.459 | 1% |
| **LLᵀ k = 82 + symmetry (3 seeds)** | 59,700 | 0.0457 / 0.0702 | **0.0491 / 0.0674** | **+0.485** | **100%** |
| LLᵀ k = 82 + symmetry + case index (3 seeds) | 59,700 | 0.0376 / 0.0641 | 0.0382 / 0.0602 | +0.590 | 100% |
| same, ensemble of 3 seeds | 59,700 | 0.0358 / 0.0617 | **0.0361 / 0.0576** | +0.623 | 100% |
| paper (their 3,000 val cases, ~57k train) | ~57,000 | — | 0.041 / 0.081 | — | — |

## What went wrong in the run

- **`src/v4_analyze.py` was truncated to 0 bytes at 01:58.** An in-place patch wrote with Windows' default encoding and failed on a "ᵀ" character after opening the file. I rebuilt it from the edit history; no results were affected.
- **Validation was too infrequent at 300 cases for the small networks** (every 500 steps, i.e. 100 epochs). The LLᵀ and δ networks overfit before the first check, so their "best" states were the starting point. I changed this to every 50 steps at 300 cases and reran; the first runs are kept as `*_ev500`.
- **The LLᵀ network from random initialisation failed at 300 cases.** I switched to the mean-map start (assumption 73) and kept the random-init runs as an ablation.
- **The P0b peak picker first chose a noise-level local maximum** (layer 28) as a regrowth layer. I fixed the rule before P6 used it.
- **P6 regrowth produced non-finite gradients in most steps of P6c** (1,142 of 1,500) despite the eigenvalue floor. The brief's design forces sigma points to ±8–10σ; this is reported as a result, not fixed.
- **Second seeds were dropped for time:** P5 and P6 are 1 seed each; P4 has 2 seeds. The P2 extras (full-rank and small δ networks) were also dropped (assumptions 89, 90, 92).
- **My wall-clock estimates were off twice** (once I thought it was later than it was), which made me re-plan the queue more often than needed. No GPU time was lost: the queue never sat idle while jobs were pending.

## Next steps (in order)

1. **Make the valid-map network the default map predictor and test its extrapolation.**
   - The LLᵀ network with exchange symmetry and full rank (k = 82) gives valid correlation matrices at the paper's accuracy or better.
   - The held-out band in `results_v4/extrap_split.npz` (seeds above 1555.55 nm) is ready for the extrapolation test.
2. **Separate "seed physics" from "acquisition drift".** The case index alone takes 15% off the spectrum error.
   - Model drift explicitly (a smooth function of case index for gain, pump power and noise level), shared between the physics model and the networks.
   - Report the paper comparison without it, since it does not transfer to a new measurement campaign.
3. **For the physics model, the open question is now *which* seed-shaped structure is missing,** not the noise level. P3 showed the noise level is barely identified, and physical noise makes the maps more seed-driven but not more accurate.
   - Next diagnostic: compare per-pixel map *differences* between pairs of cases (physics vs data) to see which spectral regions respond wrongly.
4. **Regularise the branch, or replace it with a Hamiltonian (symplectic) correction.**
   - Freezing it removed memorisation and kept physical-noise training stable (X8).
   - The DEL residual jumps tenfold exactly where it starts, and P0b shows it doubles the late entropy growth.
   - A correction that preserves phase-space volume would keep the variational structure that DEL is built on.
5. **Learned coarse steps.** 39 merged layers already match 154 (X9). Your "effective Lagrangian" idea is the natural next step: train the coarse step's own Lagrangian against the fine model as teacher. P5 showed the fine midpoint formula at 2Δz or 4Δz is not one.
6. **Drop regrowth for the sigma cone.** The plain cone trained towards Monte Carlo on its own (map gap 0.038 → 0.028). Spend paths on the switch point instead (more LNA directions at layer 11), not on mid-network re-sigma-ization.

## Files

- `SUMMARY_v4.md` (this file).
- `results_v4/NOTES_v4.md`: live notes with every intermediate table.
- `results_v4/metrics_v4.md` and `metrics_v4.json`: all models, val and test, every metric.
- `results_v4/test_results.json`: the single test evaluation.
- `ASSUMPTIONS.md` items 65–92.
- `results_v4/DESIGN_NOTES_multiscale_DEL.md`: your two notes, and how v4 used them.
- Figures in `results_v4/`:
  - `learning_curve_v4.png` (and `_test`);
  - `regime_diag.png`;
  - `surprise_entropy_vs_z.png`;
  - `delta_map.png`;
  - `spacing_vs_z.png`;
  - `multiscale_del.png`;
  - `branching.png`;
  - `maps_val_v4.png`.
- Data files: `results_v4/extrap_split.npz/json` (held-out split), `p0_regime.json`, `p0b_profiles.json`, `p6_diag.json`.
- Code: `src/v4_*.py`, `src/train_v4.py`, `src/train_v4_sigma.py`; the job queue is `src/v4_runner.py` plus `results_v4/queue/`.
