# v10 summary: testing the original multi-resolution idea

Run 2026-11-16 15:58 → 21:37 (budget 9 h, hard stop 01:28). Data protocol as v5–v9: 2,989 non-band training cases, selection only on the 70 non-band val cases, test (200) and band set (1,000) scored once at the end (21:26–21:35, after a dry run on validation data).
Base recipe = the v9 final configuration (trace shift, branch trainable at 0.3× learning rate, slope loss, fixed-reference DEL + γP0 prior, sinc pulses, one-sided ASE, learned detector response, fine drift), starting from J_s0.
Details: `results_v10/NOTES_v10.md` (live log, every decision with its numbers), `results_v10/metrics_v10.md` (all tables), `ASSUMPTIONS.md` items 165–176.

## The five answers

**1. Where is the knee?**
- *Globally* (single route, uniform steps, 2,000 training steps each): a cliff below 4 layers (96 m steps), a shoulder from 4 to 6, and a plateau from about 12 layers. By the brief's rule (within 0.005 of 20 layers) **N_knee = 12 (32 m steps)**. 39 layers is better again by 0.016, but layers bring their own branch networks, so part of that is capacity.
- *Per region* (split at 135 m, where the local disagreement and the field's spectral entropy rise): **the first 135 m does not care about step size** — one 135 m step scores the same as nine 15 m steps (val map skill +0.116 vs +0.118). **The rest of the fibre does**: 3 → 9 → 27 steps over 135–385 m give +0.057 → +0.103 → +0.124. The minimum useful step is much smaller in the high-entropy region. The low-region test is clean (no branch layers there); the high-region test also adds capacity with every layer.

**2. Do the current routes matter?** Yes, but only together. In the v9 models each route alone is poor (map skill −0.13 to +0.08); the pool of R1 and R2 gives +0.23–0.25. R2 carries the pool (dropping it costs ~0.2 skill), R1 adds ~0.11, R3 has pool weight 0 and helps only through the gate communication (~0.02).

**3. Does usage follow surprise?** Partly, and more with training. The learned gates are closed in the first 96 m and in the outer bands, and open (0.4–0.9) around the pump and the near idler from 96 m on — where the online surprise is highest. Rank correlation of gate with online surprise: +0.26 at 4,000 steps, +0.46 after 3,000 more. With the S0 local benefit: +0.30 (free gates) to +0.57 (surprise-driven gates, adaptive sub-stepping). The adaptive model puts 3.5–3.8 of 4 possible sub-steps in the two bands next to the pump and about 1 in the outer bands. But no S0 signal measured on the old routes predicted where the fine route helps (rank correlations −0.10 to −0.12), because the old coarse route was co-adapted to its own errors.

**4. Does coarse-first across the knee beat pooled?** **It beats the pooled model, but it is not better than a plain single route of the same size.**
- Against the v9 three-route pool at equal training (4,000 steps): S1a is better on maps on validation (+0.033 skill) and on held-out data (test map −0.0015 [−0.0023, −0.0008], band map −0.0006 [−0.0009, −0.0003]), with a fifth of the parameters and FLOPs; its band spectrum is slightly worse (+0.0014).
- Against a single route with the same parameter count and the same training (B, 24 uniform 16 m layers): S1a led on validation (+0.010 skill) but **ties on held-out maps** (test −0.0004 [−0.0011, +0.0002], band 0.0000 [−0.0003, +0.0003]) and is **worse on spectra** (test +0.0018, band +0.0019). The single route also beats the pool (test map −0.0010, band −0.0006).
- So the gain over the pool comes from the v10 route recipe (one trajectory at 768 shots, routes mapped from the better v9 route, layers placed by the knee), not from splitting the work into a coarse base and a gated fine residual. Coarse-first matches the best uniform route at equal cost; it does not beat it.
- Confirmed with two seeds (S3, 6,000 steps): test map 0.0832 / 0.0828, band 0.0788 / 0.0785 — level with v9 L1 (0.0828 / 0.0791; differences +0.0003 and −0.0004, intervals across zero) at 1.4 M vs 6.6 M parameters, ~6 vs ~32 GFLOPs per case and 6,000 vs 17,000 training steps, but with a worse spectrum (+0.0036 test, +0.0031 band).

**5. Where is the surprise capacity used?** In the fibre, not the measurement. Gated fine resolution in the fibre is what pays (coarse-first beats the pooled model by +0.033 val skill). Capacity added in the detector did not pass: a per-shot detector branch (D1) −0.003 and per-acquisition latents (D2) −0.001 against their matched control. D2's latents did not collapse — the per-acquisition offset is real (≈ 0.29 px RMS per case) and takes over half of the shot-to-shot jitter — but it helps only when the measured spectrum is given (diagnostic map skill +0.267 vs +0.249), which a seeds-only model cannot use.

## Stage by stage

### S0 — no training
- **Route ablation** (val, 1,024 shots; "remove" = gone from the pool and the gate communication):

| model | all | remove R1 | remove R2 | remove R3 | R1 alone | R2 alone |
|---|---|---|---|---|---|---|
| v9 L1 | +0.250 | | | +0.237 | −0.071 | −0.055 |
| v9 seed 1 | +0.226 | +0.070 | −0.019 | +0.207 | −0.078 | +0.050 |
| v9 seed 2 | +0.233 | +0.065 | −0.011 | +0.216 | −0.095 | +0.083 |
| J_s0 (v10 start) | +0.015 | −0.027 | −0.089 | +0.012 | −0.125 | −0.020 |

(val map skill; full table incl. pool-only drops in `NOTES_v10.md`.) In J_s0, R2 alone is far better than R1 alone, so the new v10 routes are mapped from R2.
- **Surprise maps** on L1 (20 coarse segments × 8 bands, R3 vs R1 standalone; `surprise_maps.png`): the local coarse-vs-fine disagreement rises ×3.7 at 135 m and is highest on the idler side and the far seed side; the fine route's spectral entropy rises between 60 and 135 m; the coarse DEL residual jumps ×1000 after 289 m (an artifact: R3 was trained with its gates open there). **No signal predicts where substituting the fine step helps R3** (rank correlations with the local benefit −0.10 DEL, −0.12 disagreement), because R3 alone is broken (val spectrum RMSE 1.14) and its later layers compensate its earlier errors.
- **Split point z_s = 135 m** (change point of the local disagreement, end of the entropy rise, the brief's default).

### S0b / S0c — knees
Single route, 2,000 steps, 768 shots, from J_s0 (`knee_global.png`, `knee_regional.png`):

| layers | 2 | 4 | 6 | 8 | **12** | 16 | 20 | 39 |
|---|---|---|---|---|---|---|---|---|
| val map skill | −0.097 | +0.066 | +0.091 | +0.090 | **+0.107** | +0.108 | +0.102 | +0.123 |
| val spectrum | 0.0749 | 0.0601 | 0.0571 | 0.0568 | 0.0555 | 0.0553 | 0.0563 | 0.0543 |
| params (M) | 0.07 | 0.22 | 0.30 | 0.37 | 0.59 | 0.81 | 0.96 | 1.92 |
| GFLOPs / case | 0.6 | 1.1 | 1.5 | 1.9 | 2.8 | 3.8 | 4.5 | 8.8 |

| regional run | [0, 135 m] | [135, 385 m] | val map skill | params (M) |
|---|---|---|---|---|
| RF (reference) | 27 × 5 m | 50 × 5 m | +0.131 | 3.77 |
| RL1 / RL3 / RL9 | 1 / 3 / 9 steps | 50 × 5 m | +0.116 / +0.118 / +0.118 | 3.69 |
| RH3 / RH9 / RH27 | 27 × 5 m | 3 / 9 / 27 steps | +0.057 / +0.103 / +0.124 | 0.30 / 0.74 / 2.07 |

- The branch output per metre is largest at 2–4 layers: at coarse steps the learned corrections do more of the work.
- RF vs the RL runs is not a clean step-size comparison: RF has one branch layer (130–135 m) that none of the RL runs has. The RL sweep among itself is clean and flat.

### S1 — coarse first, fine as residual, across the knee (4,000 steps, val)
Placement from the knee: coarse route 4 segments × 96 m (below the knee), fine route 6 sub-steps per segment = 24 × 16 m (2 × N_knee); the fine route starts open (0.5) after 135 m because the high-region sweep gained +0.067 against +0.002.

| model | val spec | val map | map skill | params | GFLOPs / case | s / step |
|---|---|---|---|---|---|---|
| **S1a** coarse-first, free gates (segment × band), budget | **0.0524** | **0.0908** | **+0.196** | 1.40 M | 6.4 | 0.17 |
| S1d adaptive 1 / 2 / 4 sub-steps per segment | 0.0547 | 0.0911 | +0.191 | 1.40 M | 6.4 | 0.25 |
| S1b surprise-driven gates (2 parameters per band) | 0.0531 | 0.0916 | +0.181 | 1.40 M | 6.4 | 0.21 |
| S1c control: v9 three-route pool | 0.0528 | 0.0926 | +0.163 | 6.65 M | ~32 | 0.36 |

- Gate maps (`gates_vs_surprise.png`): S1a closes everything in the first 96 m and the outer bands and opens 0.3–0.9 around the pump and the near idler from 96 m on. S1b's gates depend mainly on the band, not the position. S1d (`adaptive_resolution_vs_z.png`) gives the two bands next to the pump 3.5–3.8 of 4 possible sub-steps and the outer bands about 1.

### S2 — surprise capacity in the measurement (3,000 steps on S1a, val)
| run | val spec | val map | map skill | vs control |
|---|---|---|---|---|
| control (S1a + 3,000 steps) | 0.0489 | 0.0877 | +0.250 | |
| D1 per-shot detector branch, L2 budget | 0.0487 | 0.0878 | +0.247 | −0.003 |
| D2 per-acquisition offset / jitter scale / gain, seeds-only (8 prior draws) | 0.0502 | 0.0878 | +0.249 | −0.001 |
| D2 diagnostic (latents from the measured spectrum) | 0.0459 | 0.0867 | +0.267 | |

Neither passes. D2's latents did not collapse (`latents.png`): offset 0.59 prior sd (≈ 0.29 px per case), gain 0.17, jitter scale 0.06 (collapsed); with them, the learned shot-to-shot jitter falls from 0.59 to 0.25 px. The control itself equals v9 L1 on val (0.0489 / 0.0877 vs 0.0495 / 0.0877) after 7,000 steps instead of 17,000, with a fifth of the parameters and FLOPs.

### S2.5 — my own attempts (agent additions)
Each written down with its hypothesis and refutation criterion before running (NOTES 18:31); each with a matched control.

| attempt | hypothesis | result vs control | verdict |
|---|---|---|---|
| A1 pool the corrected trajectory with the coarse-only one | pooling (what the v9 routes give) helps here too | +0.252 vs +0.250 (+0.002); the coarse-only pool weight went to 0.002 | refuted |
| A2 fine route starts open, budget prunes | closed-start gates trap the model below the knee | +0.192 vs S1a +0.196; gates more open (0.40 vs 0.28), usage–surprise correlation higher (+0.37 vs +0.26) | refuted |
| A3 static regional resolution, same 24 layers (2 + 22) vs uniform | put the layers where the surprise is | +0.168 vs +0.184 (−0.016), despite 37% more branch capacity | refuted |

The uniform-24 run of A3 is also the "fine route alone" baseline for S1a: S1a is +0.012 above it.

### S3 — combine and confirm
S1a's configuration (no S2 arm and no S2.5 attempt passed), 2 seeds × 6,000 steps from J_s0:

| seed | val spec | val map | val map skill | test spec / map | band spec / map |
|---|---|---|---|---|---|
| 0 | 0.0494 | 0.0887 | +0.232 | 0.0531 / 0.0832 | 0.0573 / 0.0788 |
| 1 | 0.0499 | 0.0885 | +0.237 | 0.0537 / 0.0828 | 0.0572 / 0.0785 |

Seed spread 0.005 val skill, 0.0004 test map. Both pass S1c by a wide margin on maps (seed mean: test −0.0035 [−0.0044, −0.0026], band −0.0015), but they also trained 2,000 steps longer than S1c.

### S4 — fair comparison
| model | params | GFLOPs / case | val map skill | test spec / map | band spec / map |
|---|---|---|---|---|---|
| S1a (coarse-first) | 1,403,319 | 6.4 | +0.196 | 0.0550 / 0.0850 | 0.0572 / 0.0795 |
| **B** single route, 24 layers, branch ×1.19 | 1,410,116 | 5.9 | +0.186 | **0.0531** / 0.0854 | **0.0553** / 0.0795 |
| D (optional) three 24-layer routes pooled | 3,544,681 | 16.4 | +0.173 | 0.0535 / 0.0858 | 0.0544 / 0.0795 |
| S1c three routes at 77 / 39 / 20, pooled | 6,646,049 | ~32 | +0.163 | 0.0547 / 0.0865 | 0.0558 / 0.0802 |

All 4,000 steps from J_s0. On held-out data B = S1a on maps and better on spectra; D (same resolution) beats S1c (multiple resolutions) on maps and spectra at half the parameters.

## FINAL: test (200) and band set (1,000), scored once
Scored 21:26–21:35 by `src/v10_final.py` (24 entries, no failures), 1,024 shots, noise seed 2025, best-on-val states. Bootstrap 95% intervals and all paired differences (vs S1c, B and v9 L1) in `results_v10/metrics_v10.md`; extra pairs in `results_v10/final/paired_extra.json`.

| model | test spec | test map [95% CI] | band spec | band map [95% CI] | params | GFLOPs |
|---|---|---|---|---|---|---|
| K12 (knee, 2,000 steps) | 0.0566 | 0.0890 | 0.0567 | 0.0820 | 0.59 M | 2.8 |
| K39 (best S0b) | 0.0561 | 0.0879 | 0.0568 | 0.0815 | 1.92 M | 8.8 |
| RF (best S0c, 5 m everywhere) | 0.0556 | 0.0877 | 0.0566 | 0.0811 | 3.77 M | 17.0 |
| S1a coarse-first, free gates | 0.0550 | 0.0850 [0.0825, 0.0875] | 0.0572 | 0.0795 [0.0785, 0.0806] | 1.40 M | 6.4 |
| S1b surprise gates | 0.0549 | 0.0856 | 0.0565 | 0.0800 | 1.40 M | 6.4 |
| S1d adaptive sub-steps | 0.0555 | 0.0854 | 0.0577 | 0.0797 | 1.40 M | 6.4 |
| S1c control (v9 pool) | 0.0547 | 0.0865 [0.0838, 0.0890] | 0.0558 | 0.0802 [0.0792, 0.0811] | 6.65 M | ~32 |
| S2 control (S1a + 3,000) | 0.0529 | 0.0828 | 0.0572 | 0.0786 | 1.40 M | 6.4 |
| S2 D1 detector branch | 0.0531 | 0.0827 | 0.0572 | 0.0786 | 1.41 M | 6.4 |
| S2 D2 latents, seeds-only | 0.0545 | 0.0830 | 0.0583 | 0.0787 | 1.41 M | 6.4 |
| S2 D2 diagnostic (measured spectrum given) | 0.0487 | 0.0818 | 0.0528 | 0.0777 | | |
| A1 pooled with coarse-only | 0.0532 | 0.0828 | 0.0571 | 0.0785 | 1.40 M | 7.5 |
| A2 fine first, prune | 0.0551 | 0.0859 | 0.0571 | 0.0800 | 1.40 M | 6.4 |
| A3 regional 2 + 22 | 0.0535 | 0.0862 | 0.0555 | 0.0802 | 1.62 M | 6.4 |
| A3 uniform 24 | 0.0534 | 0.0851 | 0.0545 | 0.0793 | 1.18 M | 5.5 |
| **S3 seed 0** | 0.0531 | **0.0832** [0.0807, 0.0857] | 0.0573 | **0.0788** [0.0778, 0.0798] | 1.40 M | 6.4 |
| **S3 seed 1** | 0.0537 | **0.0828** [0.0803, 0.0852] | 0.0572 | **0.0785** [0.0775, 0.0796] | 1.40 M | 6.4 |
| B width-matched single route | 0.0531 | 0.0854 [0.0829, 0.0880] | 0.0553 | 0.0795 [0.0786, 0.0806] | 1.41 M | 5.9 |
| D three same-resolution routes pooled | 0.0535 | 0.0858 | 0.0544 | 0.0795 | 3.54 M | 16.4 |
| v9 L1 (reference) | 0.0498 | 0.0828 [0.0802, 0.0854] | 0.0542 | 0.0791 [0.0781, 0.0801] | 6.65 M | ~32 |
| v9 16-head bridge (reference) | 0.0495 | 0.0769 | 0.0543 | 0.0755 | | |
| v5 LLᵀ (reference, 3-seed mean) | 0.0597 | 0.0815 | 0.0692 | 0.0819 | 16.7 M | |

Every map of every model is a valid correlation matrix. The held-out results repeat the validation verdicts of S2 and S2.5: D1, D2 and A1 tie their control (all within ±0.0002 on maps), A2 and A3-regional are worse than their controls (+0.0005 to +0.0011 map, intervals excluding zero).

## What worked, what failed
**Worked**
- *Finding the knee and where resolution matters.* A cliff below 4 layers; nothing to gain from steps finer than 135 m in the first 135 m; steep gains from resolution after 135 m.
- *Coarse first, fine as a gated residual*, placed across the knee: as accurate on maps as the best physics model so far (v9 L1) with a fifth of the parameters and FLOPs and a third of the training, and better than the pooled three-route design at equal training.
- *Gates that learn where the fine route is needed*: closed early and far from the pump, open around the pump and near idler after ~100 m; increasingly aligned with the online surprise as they train (+0.26 → +0.46).
- *Diagnostics:* the per-acquisition offset is real (D2 latents) and accounts for half of what looked like shot-to-shot jitter.

**Did not work**
- *A real advantage of the coarse/fine split over a uniform route of the same size* (B ties S1a on maps, beats it on spectra).
- *Surprise signals from the old routes* (no correlation with where the fine step helps).
- *Surprise-driven gates and adaptive sub-stepping* as improvements over free gates (both slightly behind S1a).
- *Surprise capacity in the measurement* (D1, D2: no gain from the seeds alone).
- *All three of my own attempts* (pooling with the coarse trajectory, fine-first pruning, static regional resolution).

## Deviations from the brief
- Routes mapped from J_s0's R2, not R1 (R2 alone is far better in J_s0; S0 ablation). Logged before the knee runs.
- Split point overridden from 289 m (DEL change point, an artifact) to 135 m (local disagreement and entropy; the brief's default).
- Added references: N = 39 in S0b (the brief's "if time allows") and RF (5 m everywhere) for S0c.
- Regional gate bias rule changed before it ran: each region's own sweep instead of the comparison with RF (RF has one extra branch layer).
- S1b's online surprise is the local coarse-vs-fine disagreement; the S0 DEL signal cannot be computed online.
- S2 got a matched control (S1a + 3,000 steps, nothing added) so the pass rule could be applied; it also serves as A1's control.
- B: only the branch was widened (filters have ~70 parameters per layer).
- Regional knees by the brief's rule are "none in range" in both regions (RF's extra branch layer); the reading above uses the sweeps' shapes.
- OPTIONAL D was run. Nothing was dropped: the run finished at 21:37 with 3.5 h to spare.

## Next steps
1. **Match capacity in every resolution comparison.** One branch network per layer ties step size to parameter count; S0b and the high-region sweep are confounded. Give every route the same branch budget (e.g. branch networks per fixed length of fibre, independent of the step size) and redo the knee.
2. **Find out why B has the better spectrum.** S1a's coarse route and band-limited mixing cost ~0.002 in spectrum against a uniform route. Mixing the full field (not only the MI band) or letting the coarse route's out-of-band part be replaced too is the obvious test.
3. **Train longer.** Every run improved until its last step; S3 at 6,000 steps already matches L1 at 17,000. The coarse-first model is cheap enough (0.21 s/step) for 15,000–20,000 steps.
4. **Bridge heads on S3.** The v9 bridge (16 LLᵀ heads on W + L1) is still the best map model (test 0.0769, band 0.0755); heads on the cheaper S3 physics are the natural next bridge.
5. **Per-acquisition offset as a measured input** (diagnostic task): D2 diagnostic is the best physics map on both sets (test 0.0818, band 0.0777).

## Files
- `results_v10/`: `NOTES_v10.md`, `metrics_v10.md`, `metrics_v10.json`, `s0.json`, `decisions.json`, `final/results_final.json`, `runs/<name>/` (log, history, final.json, val predictions), `checkpoints/`.
- Figures: `knee_global.png`, `knee_regional.png`, `surprise_maps.png`, `gates_vs_surprise.png`, `adaptive_resolution_vs_z.png`, `route_ablation.png`, `latents.png`, `example_maps_v10.png`.
- Code: `src/v10_model.py` (routes on any layer boundaries; single, coarse-fine-residual, adaptive, ensemble modes; D1 / D2), `src/train_v10.py`, `src/v10_s0.py`, `src/v10_decide.py` (every stage decision), `src/v10_final.py`, `src/v10_analyze.py`, `src/v10_runner.py`. The S1c control is a v7-format run (`results_v7/runs/V10_S1c`).
