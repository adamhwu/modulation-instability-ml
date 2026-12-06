# NOTES v15: open search, beat the paper on as many of its 12 cells as possible (clean track, budget ladder)

Run window: 2026-12-05 15:42 → hard stop 2026-12-06 01:42 (system clock). The brief arrived complete (the line "=== END OF BRIEF ===" is present).
Keep-awake on until 01:50; one GPU job at a time through `src/v15_runner.py` (queue in `results_v15/queue`, runner deadline 01:25).

## S0 setup (15:42 →)

**Sets** (`src/v15_common.py`; case IDs in `sets2_v15.npz`, `sets4_v15.npz`, and as text in `sets2_v15_ids.csv`, `sets4_v15_ids.csv`):
- 2-seed: candidates = the 37,200 non-band pool cases outside train, old val, test, band and P3k. One permutation (rng 1501): VAL1k = first 1,000; R6k = the v14 2,989 training cases + the next 2,989; R12k = R6k + 5,978; R28k = R12k + 16,544 (10,689 candidates unused).
- 4-seed: candidates = the 53,941 cases outside P3k4, v14 train4 and v14 val4. One permutation (rng 1502): VAL1k4 = first 1,000; R6k4 = train4 + 2,989; R12k4; R28k4 (27,430 unused).
- Held out: P3k, band (2-seed), P3k4 (4-seed), each scored once in the FINAL. Selection only on VAL1k / VAL1k4.
- Assumptions 213–218 (ASSUMPTIONS.md): the ladder is per experiment; R6k starts with the v14 2,989 cases (the physics was fitted on them); VAL1k4 is a random draw (no band split exists for 4 seeds).

**S0 jobs queued (15:47–15:56):**
- `001` clean 2-seed physics (L1_s0, W_s0; drift at the training average; 1,024 shots) on the 2,989 new R6k cases and VAL1k.
- `002` smoke tests of the new scripts (300 steps each; nothing kept).
- `003` sanity check: v14's BRc (tasks 1–2) and E2_T4_real (task 4) re-scored on P3k with the v15 code. Only already-scored models; logged below.
- `010–019` R6k same-budget baselines for all 12 cells (paper widths, absolute phases, 3 networks each; `src/v15_paper.py`).

**Code written for S1/S2:**
- `v15_tasks.py`: tasks 3–6, architectures mlp (v14 head) / row (transformer over map rows) / tok (transformer over spectrum bins) / cnn; losses rmse (v14) or c1 (the metric itself: per-case RMSE; |wavelength error|; |wrapped phase error|).
- `v15_bridge.py`: tasks 1–2 bridge for 2 or 4 seeds (symmetric over all seed orderings), with or without physics, optional cross-fit folds.
- `v15_knn.py`: cross-fitted k-NN residual head.
- `v15_phys4.py`: 4-seed physics (2-seed network with four seed pulses), fine-tuning and caches.
- `v15_gap.py`: gap table from every stored VAL1k result.

## S1 starting points (queued 16:01; all at R6k / R6k4, selection on VAL1k / VAL1k4)

Format per attempt (rule 7): target cell(s) | hypothesis | change | VAL1k result that confirms or refutes | matched control.

- **S1-a `004` 2-seed bridge BR (tasks 1–2).** Hypothesis: the v14 clean bridge still beats the paper at R6k and gains a little from 2× the head data. Change: v14 recipe, heads trained on R6k (16 heads: 8 on W_s0, 8 on L1_s0; clean physics caches). Confirm: VAL1k < 4.1 / 8.1 and below the R6k baseline. Control: the R6k baseline (paper network, absolute phases).
- **S1-b `005a/b` v14 heads at R6k (tasks 3–6, both experiments; tag `base`).** v14 recipe unchanged (MLP 256-512-1024-2048; map input = 64 PCs; LLᵀ map output; RMSE loss), 4 heads. Sets the gap table. Control: the R6k baselines.
- **S1-c `005c` the same heads on the first 2,989 cases (2 heads).** Purpose: the first learning-curve slope on VAL1k (2,989 → 5,978) for every task 3–6 cell. This decides which cells can climb (rule 2).
- **S1-d `007` cross-fitted k-NN head (2-seed tasks 1–2).** Hypothesis: seed-local residual structure (v12: 8.6% of the spectrum residual, 11% of the map residual is seed-learnable) lowers both cells further. Change: 4-fold cross-fit bridge heads (1 head per physics run and fold) give out-of-fold residuals for all 5,978 cases; k-NN in seed space adds their kernel mean to BR. Confirm: VAL1k below BR on either cell by > 0.05. Control: BR itself.
- **S1-e `008a–c` 4-seed physics P4a and 4-seed bridge B4 (4-seed tasks 1–2).** Hypothesis: the 2-seed physics with four seed pulses, fine-tuned 4,000 steps on R6k4, is a useful base, as L1 was for 2 seeds. Change: `v15_phys4.py` (input field sums 4 seed pulses, absolute phases; drift constants; v9 L1 loss), then LLᵀ bridge heads symmetric over the 24 seed orderings (8 heads). Confirm: B4 beats the no-physics head B4n (same head, no physics; 4 heads) on VAL1k4. Refute: B4 ≥ B4n. The paper's 2.6 / 7.6 are far (v14 heads: 3.80 / 9.67 at 2,989 cases).

## S2 round 1 (queued 16:03): architecture and loss at R6k, 2 heads each, tasks 3–6 (2-seed)

Common hypothesis: with ≤ 28.5k cases the paper's plain MLPs are data-limited; (i) training on the metric itself and (ii) architectures that share weights along the wavelength axis are more data-efficient. Control for every arm: the `base` head (same data, same number of heads compared).
- **R1-T4 `006a` (map → spectrum, paper 0.9):** `c1` = base + per-case-RMSE loss; `pc256` = 256 PCs instead of 64 (hypothesis: 64 PCs discard map detail the spectrum needs); `row` = transformer over the 82 map rows, one output per row (hypothesis: spectrum bin i is mostly a function of row i, so weight sharing helps); `cnn` = 2-D CNN. Confirm: single-head VAL1k below base by > 3%.
- **R1-T3 `006b` (spectrum → map, paper 4.0):** `c1` loss; `tok` = transformer over the 82 spectrum bins that emits one row of L per bin (LLᵀ output kept). Hypothesis: the map's main term is local in wavelength (v8: r_ij ∝ u_i u_j with u the local log-slope), so per-bin weight sharing helps. Confirm: below base by > 2%.
- **R1-T56 `006c` (map → seeds, paper 4.9 / 7.3):** `c1` = |wavelength error| + |wrapped phase error| losses (the C1 metric is a mean absolute error, so the median, not the mean, is the right target); `pc256w` = 256 PCs + wide trunk; `row`, `cnn`. Confirm: either cell below base by > 3%.

**S0 sanity check (16:04, `sanity_s0.json`).** P3k labels were read once for this check, for two already-scored v14 models only; no v15 model was involved.

| v14 model | task | v14 final (P3k C1 %) | v15 code |
|---|---|---|---|
| BRc (clean bridge) | 1 | 3.5872 | 3.5872 ✔ |
| BRc | 2 | 7.5832 | 7.5832 ✔ |
| E2_T4_real (4 heads) | 4 | 1.6078 | 1.6078 ✔ |

Metric code and split access reproduce v14. Smoke tests of all new scripts passed (16:00–16:04). First observation from the smoke runs (300 steps, 1 head, not a result): the 2-D CNN on the full map already reaches T4 1.44% after 250 steps, where the v14 64-PC head ends near 1.6%. The full-resolution CNN was 0.2 s/step, so it was replaced by a stride-2 stem (now ~10 ms/step).
- **R1-4seed `006d/e` (queued 16:10):** the same arms on the 4-seed cells: T56 `c1` / `row` / `cnn` (paper 15.4 / 24.2; the R6k4 baseline is the bar to beat, since v14's paper networks already beat the paper's numbers at 2,989 cases); T4 `cnn` / `row` (paper 0.8); T3 `tok` (paper 3.9). Control: `base` (4-seed). Confirm: below base by > 3%.

**Training-script note (16:06).** The first bridge run evaluated only from step 2,000 on; v14's heads peak at steps 500–750, so the gate cost accuracy (3.74 vs 3.70 on the first head). Both scripts now evaluate every 250 steps from step 0; "never stop before step 2,000" is kept as a stopping rule only. The three heads trained with the gate were deleted and retrained.

**S1-a result (16:19): 2-seed bridge BR at R6k, 16 heads: VAL1k 3.44 / 7.16** (paper 4.1 / 8.1). Single heads 3.60–3.74 / 7.44–7.55; best steps 1,250–2,250. Confirmed against the paper; the R6k baseline comes later in the queue.

**Synthetic data with a shared acquisition state (`src/v15_synstate.py`, smoke test 16:18).** Each case gets one state (pump power, seed power, input noise, trace offset, detector gain) applied to all 1,024 shots inside the physics; spectrum and map come from the same shots. Pilot on 16 training seeds: with the prior widths × 1.29 the synthetic spectra deviate from clean physics as much as real spectra do (0.036 vs 0.034), but synthetic maps deviate only 0.044 where real maps deviate 0.076. So the state explains the spectrum spread, and about a third of the map spread (in variance); the rest is map structure the physics lacks plus measurement noise. Generation of 12,000 cases is queued as `009` (after the 4-seed physics chain).

**Checkpoint 16:30.** Done: sets, physics caches for R6k + VAL1k, sanity check, 2-seed bridge BR (3.44 / 7.16). Running: v14-recipe heads at R6k (`base`). First numbers (VAL1k, single head → 4-head ensemble): T3 4.98–5.00 → 4.58; T4 1.57 → 1.38; T56 single 7.2 / 9.3. Ensembling four heads removes 8–12% of the error, so the single heads carry a lot of variance. Queue order changed at 16:29 so the 2-seed architecture arms (R1) run before the 4-seed base heads. Written while waiting: `v15_final.py` (frozen list → one scoring), `v15_report.py` (tables, plots), `v15_ambig.py` (ambiguity share), `v15_syn.py` (bridge + out-of-fold residual bank), `v15_synstate.py`.

**S1-b results (16:23–16:34): v14-recipe heads at R6k, 2-seed, VAL1k C1 %** (single heads → 4-head ensemble; paper):
- T3 spectrum → map: 4.98–5.00 → **4.58** (4.0)
- T4 map → spectrum: 1.57 → **1.38** (0.9)
- T5 map → wavelengths: 6.9–7.3 → **6.01** (4.9)
- T6 map → phase: 9.1–9.4 → **8.31** (7.3)

**Reading v13 again for the ladder (16:43).** v13's 40k-case rebuild, scored as a 3-network ENSEMBLE on P3k, got T3 3.71, T4 0.96, T6 6.86 (single networks 4.20 / 1.07 / 7.87). So at the top rung the same-budget baseline ensemble will itself sit near the paper's numbers on T3 and T6: a win there needs a real margin over the baseline, not just over the paper. v13 also showed that true seeds + physics add only 0.17 points to the spectrum → map head, so a "predict seeds, run physics" pipeline for T3 is not worth its cost.

**R1-T4 first results (16:36–16:41, VAL1k, single head / 2-head ensemble; control `base` 1.57 / ~1.45):**
- `c1` (per-case RMSE loss): 1.574, 1.576 / 1.453 → no gain. Refuted for this head.
- `pc256` (256 PCs): 1.371, 1.375 / **1.246** → −13%. Confirmed: 64 PCs discard map detail the spectrum needs.
- `row`, `cnn`: running.

**Efficiency (16:35).** Head training uses ~11–24% of the GPU (the Python loop is the limit). Added `--vmap 1`: all heads of a family train together in ONE process with `torch.func.vmap` over stacked parameters (own initialisation and own batches per head, so the ensemble members stay independent). Still one GPU job at a time. New vmap-safe transformer variants `row2` / `tok2` (explicit attention). Smoke test queued (`005da`).
- `row` (transformer over map rows, 1 head, 16:47): **1.243** single head (base single 1.57: −21%; pc256 single 1.37). Confirmed. It needed 23,000 steps and 8.6 min for one head, so the second sequential head was cancelled and the arm re-queued with the vectorised trainer.
- vmap smoke test (16:49): all five families run; the three-head CNN reached T4 1.17 (ensemble of 3) after only 500 steps in 0.5 min, at 83% GPU use.

**Checkpoint 16:50.** Queue now: R1 arms with `--vmap` (T4 cnn / row2 / pc1024; T3 c1 / tok2; T56 c1 / pc256w / cnn / row2), then 4-seed base + arms, learning-curve points at 2,989 cases, cross-fit + k-NN, 4-seed physics chain, synthetic-state generation, R6k baselines.

**Checkpoint 17:00.** R1-T4 `cnn` (2 heads, vmap) on VAL1k: single heads 1.084 (5k steps) → 1.039 → 1.015 → 1.006 (20k steps), still running. That is −36% against the base head (1.57) and the best T4 arm by far (row 1.24, pc256 1.37). To save GPU time the remaining R1 arms were cut to 15,000 steps; `row2` and `pc1024` were dropped for T4 (the CNN dominates), `pc256w` for T56. Added arm for T3: `unet` (small 2-D U-Net on the outer grid of spectrum bins; hypothesis: the map has diagonal / anti-diagonal structure that an image-to-image network shares weights over; confirm: below base single 4.98 by > 2%; control: base).

**R1-T4 `cnn` result (17:02): single heads 1.000 / 1.002, 2-head ensemble 0.977 on VAL1k (paper 0.9; base 4-head ensemble 1.38).** Confirmed (−36% single head). The two CNN heads agree closely (ensemble gain only 2.5%, against 12% for the MLP heads), so the CNN is limited by bias, not variance: more heads will not help; more data or more capacity might.
- Next for T4 (queued 17:03): (i) `005dd` the same CNN on the first 2,989 cases → learning-curve slope; (ii) `005g` R12k, 2 heads, 20k steps. Ladder rule: at R6k the CNN is 8.5% above the paper, and v13's curve for this task was steep (paper network 1.96 → 1.07 from 3k to 40k), so R12k could beat 0.9. Baseline for R12k is trained only if the cell ends there. (iii) `005h` `cnnL` = 96 base channels at R6k (hypothesis: bias-limited → capacity helps; confirm: single head < 0.98; control: cnn).

**T4 learning curve for the CNN (17:10, VAL1k, 2-head ensemble):** 2,989 cases 1.227 → 5,978 cases 0.977. Each doubling removes 20% (log–log slope −0.33). Extrapolated: R12k ≈ 0.78, R28k ≈ 0.59, against the paper's 0.9. Rule 2 is met for this cell: R12k could beat the paper, so `005g` (R12k CNN) stays queued and the R12k baseline will be trained for it.

**R1-T3 `c1` result (17:13):** single heads 4.992 / 4.992, 2-head ensemble 4.72 (base single 4.98–5.00, 4-head ensemble 4.58). No gain: refuted, as for T4. The per-case-RMSE loss is not what limits the MLP heads.

**R1-T3 `tok2` result (17:18):** transformer over the 82 spectrum bins emitting rows of L: single heads 4.758 / 4.735, 2-head ensemble **4.40** (base: single 4.98–5.00, 2-head ≈ 4.72, 4-head 4.58; paper 4.0). Confirmed (−5% single, −7% at equal ensemble size). Reading single vs ensemble as bias² + variance/n: tok2 bias ≈ 4.02, base bias ≈ 4.44. So T3 at R6k is variance-limited: a large tok2 ensemble would sit right at the paper's 4.0, and more data should push it below.

**Queue order changed (17:19).** The 4-seed physics chain (S1-e, ~60 min, mandatory) moved ahead of the 4-seed architecture arms so it starts by ~18:00: order is now T3 unet → T56 arms → T4 CNN at R12k → 4-seed base heads → 4-seed physics + bridge → the rest.

**R1-T3 `unet` stopped early (17:22).** At 5,000 of 10,000 steps the two heads were at 5.79 / 5.72 on VAL1k, 15% worse than the base head at the same point (5.01) and slow (0.05 s per step for two heads). Refuted for this size and budget: an image-to-image network has no advantage here, probably because the map's structure is tied to absolute wavelength (pump, detector edges) rather than being translation-invariant. The job was killed to save ~5 min of GPU time; not pursued.

**Attempt T3-R12k (`005ga`, queued 17:24).** Target: 2-seed task 3 (paper 4.0). Hypothesis: `tok2` is variance-limited at R6k (bias ≈ 4.0, single 4.75), so doubling the real data lowers bias and variance together. Ladder check (rule 2): R6k best is 4.40 with two heads, 10% above the paper; v13's curve for this task fell 16% from 3k to 40k for single networks and the ensemble gain is ~8%, so R12k with 4 heads could reach ~4.0–4.1. Change: `tok2` on R12k, 4 heads, 20k steps. Confirm: 4-head ensemble ≤ 4.10 on VAL1k (then 8 heads or R28k can pass 4.0). Refute: > 4.25. Matched control: the `base` MLP head on R12k, 4 heads (same data, same ensemble size).

**R1-T56 `c1` result (17:24):** the same MLP head trained on |wavelength error| + circular |phase error| (the metric's own form) instead of squared error. VAL1k single heads: T5 4.55 / 4.45, T6 8.92 / 8.89 (base single: T5 6.9–7.3, T6 9.1–9.4). 2-head ensemble: **T5 4.23, T6 8.36** (base 4-head: 6.01 / 8.31; paper 4.9 / 7.3). Confirmed for T5 (−37% per head): the C1 metric is a mean absolute error and the wavelength error distribution has heavy tails (ambiguous cases), so the L1 loss, which targets the median, is the right loss. T5 is below the paper at R6k already. T6 gains only 3% per head.

**Checkpoint 17:30.** Best VAL1k per 2-seed cell so far (all R6k): T1 3.44 (BR), T2 7.16 (BR), T3 4.40 (tok2 ×2), T4 0.977 (cnn ×2), T5 4.23 (c1 MLP ×2), T6 8.31 (base ×4). Below the paper's number already: T1, T2, T5. Running: T56 `cnn` (criterion 1.93 at 5k steps against 2.15 for the c1 MLP), then `row2`, then T4 CNN at R12k, T3 tok2 at R12k, 4-seed base heads, 4-seed physics chain. `v15_final.py --dry` and `v15_report.py --dry` were tested on VAL1k with a throw-away frozen list (numbers match the training logs). New helper `v15_pool.py` (VAL-only pools of stored families).

**R1-T56 `cnn` result (17:32):** 2-D CNN on the map with the c1 loss. VAL1k single heads: T5 3.74 / 3.65, T6 7.88 / 7.94; 2-head ensemble **T5 3.61, T6 7.66** (paper 4.9 / 7.3; c1 MLP 4.23 / 8.36; base 6.01 / 8.31). Confirmed (−18% T5, −11% T6 per head against the c1 MLP). T5 is 26% below the paper at R6k. T6 is 5% above it. VAL-only pools (`v15_pool.py`): cnn + base 4.55 / 7.55; cnn + c1 3.73 / 7.60: pooling with the weaker MLP families gains 1% on T6 and costs T5, so not used.
- T3 pools on VAL1k: tok2 ×2 + base ×4 = **4.18** (tok2 alone 4.40, base alone 4.58): for T3 the families are complementary, as expected for a variance-limited task.

**Attempt T56-R12k (`005gb`, queued 17:33).** Target: 2-seed task 6 (paper 7.3; task 5 rides along). Hypothesis: the CNN heads agree closely (ensemble gain 3%), so the cell is bias-limited and more real data is the lever, as for T4 where doubling the data removed 20%. Ladder check (rule 2): R6k is 5% above the paper; half of T4's doubling gain would be enough. Change: the same CNN on R12k, 2 heads, 20k steps. Confirm: T6 ≤ 7.3 on VAL1k. Refute: > 7.5. Control: the R6k CNN (same architecture and head count).

**R1-T56 `row2` result (17:37):** transformer over map rows, c1 loss: single heads T5 4.71 / 4.63, T6 7.97 / 8.26; 2-head ensemble T5 4.55, **T6 7.79**. Worse than the CNN on T5 (3.61), close on T6 (7.66). VAL1k pools: cnn + row2 3.93 / 7.46; cnn + row2 + c1 MLP (6 heads, 3 families) **3.86 / 7.31**. For phase, different architectures make different errors: the three-family pool is level with the paper's 7.3 at R6k. For wavelengths the CNN alone is best. (Phase errors of the CNN are broad, median 19°, mean 28°; only 4.7% of cases are off by more than 90° and they carry 21% of the error, so T6 is a regression-accuracy problem more than a flip problem.)

**Attempt SYN (`005h`, `005ha`, `005hb`, queued 17:38): physics as a synthetic-data generator with a shared acquisition state, tasks 3–6.**
- Target cells: 2-seed T3 (4.40 vs 4.0), T4 (0.977 vs 0.9), T6 (7.66 vs 7.3), all at R6k, where a gain would mean the paper is beaten with a tenth of its data.
- Bank `s2b` (agent addition): 12,000 synthetic cases. Each = L1 physics (fitted on the first 2,989 R6k cases) run with ONE acquisition state for all 1,024 shots (pump power, seed power, input noise, trace offset and gain inside the detector; widths calibrated on 256 R6k cases), then corrected by the R6k bridge heads (L1 heads of BR) exactly as real cases are. Spectrum and map of a synthetic case therefore share shots, state and model. Nothing outside R6k is used (rule 3).
- Hypothesis: the R6k heads are limited by seed coverage; 12,000 extra seed pairs with physically linked spectrum–map pairs lower the error. v14's synthetic bank (independent residuals for spectrum and map) hurt tasks 3–4; the shared state should fix that.
- Change: one synthetic batch per real batch (weight 1.0), same architecture and loss, 12k steps, 2 heads: T4 `cnnsyn`, T56 `cnnsyn`, T3 `tok2syn`.
- Confirm: 2-head VAL1k below the matched control (same architecture, real data only: T4 0.977, T56 3.61 / 7.66, T3 4.40) by > 2%. Refute: equal or worse. If confirmed, the lever is carried to the higher rungs with a bank from that rung's models.

**T4 at R12k (17:46): CNN, 2 heads: single 0.813 / 0.823, ensemble 0.788 on VAL1k (paper 0.9).** Confirmed; the learning curve predicted 0.78. T4 curve for the CNN: 2,989 → 1.227, 5,978 → 0.977, 11,956 → 0.788 (−20% per doubling, still straight on a log–log plot). The cell stops climbing here: R12k beats the paper by 12% with a fifth of its data. The R12k same-budget baseline (paper network ×3) is queued as `005gc`.

**Priority review 17:50 (first ~90-min review of S2).** VAL1k gaps to the paper, 2-seed, best so far: T1 −16% (R6k), T2 −12% (R6k), T5 −26% (R6k), T4 −12% (R12k), T6 +0.1% (R6k pool) / +5% (single family), T3 +4.5% (R6k pool) / +10% (single family). Reasons for the order of the queue from here:
1. T3 and T6 at R12k (running / next): both are within 5–10% and still data-limited; highest payoff per GPU minute.
2. 4-seed starting points and arms (`005gd–gf`, ~40 min): nothing is known yet about 6 of the 12 cells; T5–6 there are expected wins (v14's networks already beat the paper's 15.4 / 24.2 at 2,989 cases), T3–4 unknown.
3. Synthetic bank with shared acquisition state (`005h–hb`, ~40 min) for T6 and T3 at R6k; the T4 arm moved to the back (`006db`) because T4 already wins at R12k.
4. 4-seed physics + bridge (`006cc–ce`, ~60 min): mandatory S1 item, but its cells (4-seed T1–2, paper 2.6 / 7.6) had the largest gaps in v14 (3.80 / 9.67 at 2,989 cases), so it cannot change the priorities; it now starts around 19:45 instead of inside S1. This is a deviation from the brief's S1 timing, made to keep the open search on the cells that can win.
5. R6k baselines for all 12 cells (~30 min) after that; final-rung baselines as each cell settles.

**T3 at R12k (18:01): `tok2`, 4 heads: singles 4.12–4.15, 4-head ensemble 3.63 on VAL1k (paper 4.0).** Confirmed well past the 4.10 bar. Doubling the data took the single heads from 4.75 to 4.14 (−13%), and four heads instead of two add the rest. For scale: v13's paper-network ensemble needed 40k cases for 3.71 on P3k. The matched MLP control at R12k is running; the R12k same-budget baseline is queued (`005gca`).
- T3 control at R12k (18:06): `base` MLP, 4 heads: singles 4.39–4.46, ensemble 3.98. So tok2 beats the matched MLP by 0.34 points (−9%) at equal data and head count; the pool of both families (8 heads) gives **3.58** on VAL1k. Note that even the plain MLP ensemble reaches the paper's 4.0 at R12k: the same-budget baseline will be close to the paper here, and the margin over the baseline is what has to hold on P3k.

**Checkpoint 18:07.** Best VAL1k per 2-seed cell: T1 3.44 (R6k), T2 7.16 (R6k), T3 3.58 (R12k pool), T4 0.788 (R12k cnn), T5 3.61 (R6k cnn), T6 7.31 (R6k 3-family pool). Five of six are below the paper on VAL1k; T6 is level. Running: T56 CNN at R12k. Then: R12k baselines for T4 / T3, 4-seed base heads and arms, synthetic bank + arms, 4-seed physics chain, R6k baselines.

**T56 at R12k (18:14): CNN, 2 heads: singles T5 2.54 / 2.54, T6 5.72 / 5.75; ensemble T5 2.46, T6 5.58 on VAL1k (paper 4.9 / 7.3).** Confirmed far past the bar (T6 ≤ 7.3): doubling the data removed 32% (T5) and 27% (T6). The CNN on the inverse tasks is strongly data-limited at these sizes. With this, all six 2-seed cells are below the paper's numbers on VAL1k using at most 11,956 real cases (a fifth of the paper's). R12k same-budget baselines for T3, T4, T56 are queued (`005gc`, `005gca`, `005gcb`).
- Check on the size of the jump (is anything leaking?): R12k adds only cases from the same shuffled candidate pool, VAL1k was removed from that pool first, and the model sees no case index. The same step for T4 (−20% per doubling, three points on a line) and T3 (−13% single head) is smooth. Held-out P3k was drawn from the same pool in v13, so the gain should carry over; the FINAL will show it.

**Queue trimmed (18:18), reasons.** Dropped: `cnnL` (wider CNN for T4 at R6k; T4 already wins at R12k and the capacity question no longer decides anything) and the 2,989-case learning-curve points for the MLP `base` heads (the ladder decisions were made with the CNN / tok2 curves instead; the curves in the report use R6k and R12k points). Time saved (~20 min) goes to the 4-seed cells, where nothing is known yet.

**Checkpoint 18:30.** R12k same-budget baselines (paper network, 3 nets) on VAL1k: T4 single 1.33 / 1.25 / 1.22, ensemble **1.16** (ours 0.788, paper 0.9). T3: first net 5.13 (ours 3.58 pool; 6.6 min per net, so ~20 min for the three). T56 baseline next. Then 4-seed base heads and arms. Map-output baselines are the most expensive item on the ladder (≈ 20 min at R12k, ≈ 45 min at R28k), which is counted in when deciding whether a 4-seed cell may climb.

**R12k baselines (18:41) and GPU budget (18:48).** T3 baseline at R12k (paper network ×3): singles 5.13 / 5.13 / 5.16, ensemble **4.67** on VAL1k (ours 3.58; paper 4.0). The T56 baseline is training (> 6 min per net). Baselines turn out to cost 2–3× my estimate, so the plan from here was re-budgeted (≈ 260 GPU-minutes of committed work against 350 available before S3):
- 4-seed first look slimmed to: `base` control with 2 heads per task, CNN for T56 and T4, tok2 for T3 (the 4-seed `c1` MLP and `row2` arms are dropped: the 2-seed results rank the CNN above both).
- Rungs a cell only passed through get a 1-net baseline for the learning-curve plot (assumption 218); the final rung of every cell gets the full 3-net baseline.
- Synthetic-bank arms moved behind the 4-seed work and the bank cut to 8,000 cases.

**Checkpoint 19:00.** 2-seed status on VAL1k (best | budget | same-budget baseline | paper): T1 3.44 | R6k | pending | 4.1 · T2 7.16 | R6k | pending | 8.1 · T3 3.58 | R12k | 4.67 | 4.0 · T4 0.788 | R12k | 1.16 | 0.9 · T5 2.46 | R12k | ~7.9 (2 of 3 nets) | 4.9 · T6 5.58 | R12k | ~9.6 (2 of 3 nets) | 7.3. The baseline networks are the paper's SI widths (up to 16,384 units, ~180M weights), which is why they take 6–8 min each on this GPU. Written while waiting: `v15_freeze.py` (freeze plan → `frozen.json` + table for NOTES, checks that every stored network exists). Next on the GPU: 4-seed first look (`005gd–gf`, ~25 min).

**T56 baseline at R12k (19:00):** paper network ×3: singles T5 7.67 / 8.51 / 8.34, T6 9.26 / 10.45 / 10.17; ensemble **7.47 / 8.98** on VAL1k (ours 2.46 / 5.58; paper 4.9 / 7.3). The paper's map → seeds network needs far more than 12k cases; the CNN with the absolute-error loss does not.

**4-seed `base` heads at R6k4 (19:05, VAL1k4, 2 heads; control for the 4-seed arms):** T3 single 5.57 / 5.58, ensemble 5.30 (paper 3.9) · T4 1.57 / 1.53, ensemble 1.44 (paper 0.8) · T5 13.59, T6 22.12 (paper 15.4 / 24.2). The T56 heads stop improving after 500 steps: a constant prediction scores criterion 1.99 (i.e. ≈ the paper's two numbers) and the trained head 1.80. So the paper's 4-seed inverse numbers are close to chance level (a random phase gives 25%), and "beating the paper" there means little by itself; the same-budget baseline is the real bar for 4-seed T5–6.

**4-seed T56 `cnn` at R6k4 (19:13):** 2-head ensemble T5 12.21, T6 21.72 on VAL1k4 (base 13.59 / 22.12; paper 15.4 / 24.2). Confirmed against the control on T5 (−10%), marginal on T6 (−2%). Both below the paper; whether they beat the R6k4 baseline decides the cells.

**Attempt 4-seed T4 at R12k (`005gg`, queued 19:15).** Target: 4-seed task 4 (paper 0.8). The R6k4 CNN is at 0.95 single head after 10k of 15k steps (base 1.53–1.57), i.e. ~15–19% above the paper. Hypothesis: same data scaling as the 2-seed CNN (−20% per doubling) → R12k ≈ 0.75. Change: same CNN, R12k4, 2 heads, 20k steps. Confirm: ensemble ≤ 0.80 on VAL1k4. Refute: > 0.84 (then R28k would be needed and its 3-net baseline alone costs ~50 min; decide then). Control: the R6k4 CNN.

**4-seed arms at R6k4 (19:17–19:22, VAL1k4, 2 heads each):**
- T4 `cnn`: singles 0.951 / 0.947, ensemble **0.924** (base 1.44; paper 0.8). Confirmed (−36%, the same factor as in the 2-seed experiment).
- T3 `tok2`: singles 5.17 / 5.18, ensemble **4.86** (base 5.30; paper 3.9). Confirmed (−8%), gap to the paper 25%.

**Gap table after S1/R1 (19:23; VAL1k / VAL1k4, best model so far; gap = ours ÷ paper − 1).**

| cell | paper | best VAL | budget | model | gap |
|---|---|---|---|---|---|
| 2-seed T1 | 4.1 | 3.44 | R6k | bridge BR ×16 | −16% |
| 2-seed T2 | 8.1 | 7.16 | R6k | bridge BR ×16 | −12% |
| 2-seed T3 | 4.0 | 3.58 | R12k | tok2 ×4 + base ×4 | −11% |
| 2-seed T4 | 0.9 | 0.788 | R12k | cnn ×2 | −12% |
| 2-seed T5 | 4.9 | 2.46 | R12k | cnn ×2 | −50% |
| 2-seed T6 | 7.3 | 5.58 | R12k | cnn ×2 | −24% |
| 4-seed T1 | 2.6 | – | – | bridge B4 pending (v14 head at 2,989: 3.80) | (+46%) |
| 4-seed T2 | 7.6 | – | – | bridge B4 pending (v14 head at 2,989: 9.67) | (+27%) |
| 4-seed T3 | 3.9 | 4.86 | R6k | tok2 ×2 | +25% |
| 4-seed T4 | 0.8 | 0.924 | R6k | cnn ×2 | +16% |
| 4-seed T5 | 15.4 | 12.21 | R6k | cnn ×2 | −21% |
| 4-seed T6 | 24.2 | 21.72 | R6k | cnn ×2 | −10% |

**Priority review 19:23.** Eight cells are below the paper on VAL; the open ones are 4-seed T4 (+16%), T3 (+25%), T1–2 (bridge pending). Order and reasons:
1. 4-seed T4 at R12k (running): smallest gap, steep curve.
2. 4-seed T3 at R12k (`005gh`, tok2 ×4 + base ×4 control): hypothesis: the 2-seed step R6k → R12k took T3 from 4.40 (2 heads) to 3.58 (8-head pool), −19%; the same factor gives ≈ 3.95 here, so R12k is borderline and R28k would follow. Confirm: pool ≤ 4.05 on VAL1k4 (then R28k is expected below 3.9). Refute: > 4.2 (stop the cell: R28k would not reach 3.9, and its baseline costs ~45 min).
3. 4-seed physics + bridge (mandatory, ~60 min), then final-rung baselines, R6k baselines, k-NN head.
4. Synthetic-bank arms only if time remains: they could lower the budget of cells that already win, but cannot add a cell.

**4-seed T4 at R12k (19:31): CNN, 2 heads: singles 0.810 / 0.803, ensemble 0.778 on VAL1k4 (paper 0.8).** Confirmed by the letter (≤ 0.80), but the margin is 2.8% and a 1,000-case VAL set cannot promise that on P3k4. Curve: 5,978 → 0.924, 11,956 → 0.778 (−16% per doubling). R28k would give ≈ 0.63. Decision deferred until the 4-seed T3 result at R12k is in (both climbs to R28k together cost ≈ 130 GPU-minutes with their baselines).

**Attempt 4-seed T4 at R28k (`006ca`, queued 19:37).** Target: 4-seed task 4 (paper 0.8). R12k gives 0.778 on VAL1k4, below the paper but inside the noise of a 1,000-case set. Hypothesis: the curve (−16% per doubling) continues → ≈ 0.63 at R28k, a margin that survives the held-out set. Change: same CNN on R28k4, 2 heads, 30k steps. Confirm: ≤ 0.70. Refute: > 0.74. Control: the R12k CNN. The R12k model is kept as a runner-up (lower budget); the 3-net baseline is trained at R28k (`006ch`), a 1-net baseline at the lower rungs only if time allows.

**Queue order from here (19:38):** 4-seed T4 R28k → 4-seed T3 R28k (if its R12k result allows) → 4-seed physics + bridge (cap 60 min) → R6k baselines for the cells that finish at R6k (2-seed T1–2, 4-seed T5–6) → R28k baselines → 4-seed T1–2 baselines → 1-net curve baselines → k-NN head → synthetic arms (only if time remains).

**4-seed T3 at R12k (19:43): `tok2`, 4 heads: singles 4.81–4.86, ensemble 4.40 on VAL1k4 (paper 3.9).** Refuted (bar was ≤ 4.05; stop rule > 4.2). Doubling the data moved the single heads only from 5.17 to 4.85 (−6%; the 2-seed step was −13%), so even R28k with a two-family pool would land near 3.95–4.0, not safely below 3.9, and its baseline alone costs ~45 min. The cell stops here: 4-seed T3 is reported as not beating the paper. The MLP control at R12k was cancelled (no pool is needed for a cell that stops) to save 6 min.
- Why 4-seed T3 is harder (my reading, not tested): with four seeds the map has more independent structure per case than the 82-bin mean spectrum can determine, so the missing information, not the amount of data, sets the floor.

**4-seed T4 at R28k (19:57): CNN, 2 heads: singles 0.677 / 0.681, ensemble 0.642 on VAL1k4 (paper 0.8).** Confirmed (bar ≤ 0.70). Curve: 5,978 → 0.924, 11,956 → 0.778, 28,500 → 0.642 (−16% and −14% per doubling). This cell finishes at R28k (half the paper's data) with a 20% margin; the R12k model (0.778) is kept as a lower-budget runner-up. R28k 3-net baseline queued (`006ch`).

**Checkpoint 19:58.** Nine cells below the paper on VAL (2-seed all six; 4-seed T4, T5, T6); 4-seed T3 stopped at R12k (4.40 vs 3.9); 4-seed T1–2 wait for the physics chain, which started at 19:57 (`006cc`).

**S1-e 4-seed physics P4a (20:22).** L1 network with four seed pulses (absolute phases, drift constants), fine-tuned 4,000 steps on R6k4 in 25.5 min. Validation (100 VAL1k4 cases, 512 shots; RMSE in raw units): spectrum 0.0995 → 0.070, map 0.132 → 0.122; best spec + map 0.188 at step 3,800 (0.231 at step 0). For comparison the 2-seed L1 physics leaves 0.034 (spectrum) and 0.076 (map) on its cases, so the 4-seed physics is about twice as far from the data, and most of its gain came in the first 200 steps. Expectation for the bridge (written before its result): B4 will be at best level with the no-physics head B4n.

**Checkpoint 20:25.** Running: physics cache for R6k4 + VAL1k4 (~11 min), then B4 (8 heads) and B4n (4 heads). Freeze plan drafted (`src/v15_plan.py`, 32 entries; `v15_freeze.py --check` lists what is still to be trained: the R6k / R28k baselines and the 4-seed bridge).

**S1-e first bridge heads (20:43).** B4 single heads at R6k4 on VAL1k4: spectrum 2.84–2.86, map 8.54–8.57 (paper 2.6 / 7.6; v14's no-physics head at 2,989 cases: 3.80 / 9.67). The heads peak at 750–1,000 steps and agree closely, so most of the accuracy comes from the physics base, against my expectation of 20:22. B4n control still to run.

**Attempt 4-seed T1 at R12k (`006cea`, `006ceb`, queued 20:44).** Target: 4-seed task 1 (paper 2.6; gap ≈ +8%), task 2 rides along (gap ≈ +12%). Hypothesis: the heads overfit within 1,000 steps at R6k, so twice the head data lets them learn a larger correction; the physics P4a (fitted on R6k4 only) is reused, which stays inside rule 3. Change: cache P4a on the 5,978 extra R12k4 cases, train 4 heads on R12k4. Confirm: 4-head ensemble spectrum ≤ 2.72 on VAL1k4 (then R28k could reach 2.6). Refute: > 2.76 (stop; the cell stays at R6k). Control: B4 at R6k (first 4 heads).

**4-seed T1 at R12k cancelled before it ran (20:49).** Check on the cached physics (CPU, VAL1k4): P4a alone scores T1 2.96 / T2 8.85; the train-mean predictor 4.68 / 9.87. So the bridge heads (2.85 / 8.55 single) add only 4% and 3% to the physics. Doubling the head data cannot be expected to add another 8% (T1) or 12% (T2), and the physics itself gained little after its first 200 fine-tuning steps. The attempt is withdrawn as not worth 17 GPU-minutes (plus ~40 more for R28k); 4-seed T1–2 stay at R6k4 and are reported as not beating the paper. What this does show: the 2-seed physics carries over to four seeds with a 25-minute fine-tune and beats the no-physics route by a wide margin (see B4n below).

**S1-e result (20:50): 4-seed bridge B4 at R6k4, 8 heads: VAL1k4 T1 2.82, T2 8.52** (paper 2.6 / 7.6). First B4n control head (same head, no physics): 3.01 / 8.60. Correction to the 20:49 note: the no-physics head is NOT far behind (5% on the spectrum, level on the map), so "beats the no-physics route by a wide margin" was wrong; the B4-vs-B4n verdict follows when the four B4n heads are in.

**Attempt 4-seed T1–2, no-physics head at R12k (`006cec`, queued 20:51).** Target: 4-seed tasks 1–2. Observation: the symmetric LLᵀ head without physics reaches 3.01 / 8.60 alone at R6k4, where v14's plain head had 3.80 / 9.67 at 2,989 cases. Unlike the physics bridge, this head is data-limited, so it may keep falling along the ladder. Hypothesis: ≥ 8% per doubling on the spectrum. Change: B4n on R12k4, 4 heads. Confirm: 4-head ensemble T1 ≤ 2.72 on VAL1k4 (then R28k can reach 2.6) or T2 ≤ 7.9. Refute: T1 > 2.76 and T2 > 8.1 (stop both cells at R6k). Control: B4n at R6k4 (4 heads).

**S1-e verdict (20:55): B4 (physics, 8 heads) 2.82 / 8.52; B4n (no physics, 4 heads) 2.91 / 8.44; equal-weight pool of the two 2.78 / 8.36 on VAL1k4** (paper 2.6 / 7.6). Confirmed for the spectrum (physics −3%), refuted for the map (physics +1%). The two routes make different errors (the pool beats both). Gap to the paper: +7% and +10%. Running: B4n at R12k4.

**Checkpoint 20:56.** VAL status, 4-seed: T1 2.78 (R6k pool), T2 8.36 (R6k pool), T3 4.40 (R12k, stopped), T4 0.642 (R28k), T5 12.21, T6 21.72 (R6k). 2-seed unchanged (all six below the paper). Queue after the B4n waypoint: R6k baselines for 2-seed T1–2 and 4-seed T5–6, the R28k baseline for 4-seed T4, the remaining baselines, held-out physics cache, k-NN head, synthetic arms.

**4-seed T1–2, no-physics head at R12k (21:03): B4n, 4 heads: singles 2.86–2.92 / 8.32–8.35, ensemble 2.743 / 8.176 on VAL1k4** (R6k: 2.910 / 8.439; paper 2.6 / 7.6). Between the bars for T1 (confirm ≤ 2.72, refute > 2.76); refuted for T2 (> 7.9). Curve per doubling: T1 −5.7%, T2 −3.1%.
- **T1 → R28k (`006ced`, started 21:02).** Rule 2: extrapolating −5.7% per doubling gives ≈ 2.55 at R28k, below the paper's 2.6, and the physics heads (trained on R6k4 ⊂ R28k4) can be pooled in at no extra data. Hypothesis: B4n at R28k4 ≤ 2.60 alone, ≤ 2.56 pooled with B4. Confirm: pool ≤ 2.56 on VAL1k4. Refute: pool > 2.60 (then T1 is reported as not beating the paper). Control: B4n at R12k. Its 3-net T1 baseline at R28k is queued (`015a`).
- **T2 stays at R6k.** Its curve gives ≈ 7.9 at R28k, above 7.6, so rule 2 does not let it climb; its frozen model will be the R6k pool (B4 + B4n, 8.36) with the R6k baseline. The R28k head's map output will be scored as an extra (no same-budget baseline: 3 map-output baseline nets at R28k cost ~45 min).

**4-seed T1 at R28k, first heads (21:13):** B4n singles 2.71–2.72 / 8.00–8.03; 3-head ensemble 2.595 / 7.885; pooled with the R6k physics heads (weights 0.2 / 0.8 … 0.5 / 0.5): 2.57–2.60 / 7.92–8.06 on VAL1k4 (paper 2.6 / 7.6). On the line: 1% under the paper is far inside the selection noise.
**Attempt B4-more (`006cee`, queued 21:14).** Target: 4-seed T1 margin. (i) `B4c`: the same no-physics head trained with the per-case RMSE loss (hypothesis: the spectrum cell's metric is a mean of per-case RMSEs, and a global-RMSE loss over-weights a few bad cases; confirm: single head ≤ 2.66 against 2.71–2.72; control: B4n heads). (ii) B4n heads 4–7 (ensemble 4 → 8; expected −1%). If neither moves T1 below ≈ 2.55 the cell is frozen as it is and will probably come out level with the paper.

**B4-more, part (i) (21:20): `B4c` (no-physics head, per-case RMSE loss) at R28k4: singles 2.599 / 2.606 (spectrum), 7.86 / 7.87 (map); 2-head ensemble 2.529 / 7.761 on VAL1k4** (B4n singles 2.71–2.73 / 8.00–8.03; paper 2.6 / 7.6). Confirmed (bar ≤ 2.66): −4% on the spectrum, −2% on the map per head. Here the loss matters, unlike for the T3 / T4 MLP heads: the bridge's default loss is a global RMSE over spectrum and map together, and the per-case form matches both cells' metric. Part (ii) (more B4n heads) was replaced by B4c heads 2–7 (same GPU time, better family).

**Priority review 21:22.** VAL status: below the paper in 10 cells (2-seed all six; 4-seed T1 2.53 with two B4c heads, T4, T5, T6), close in one (4-seed T2 7.76 vs 7.6), out of reach in one (4-seed T3 4.40 vs 3.9). No further search is planned after the B4c heads; the remaining ~2 h 40 of GPU time before S3 go to what makes the results count (rule 6), in this order and for these reasons:
1. B4c heads 2–7 (running): widens the only thin margin (4-seed T1) and decides whether T2 gets near 7.6.
2. Baselines of cells that finish at R6k (2-seed T1–2; 4-seed T5–6) and the R28k baselines (4-seed T4, T1): without them no win can be claimed.
3. Baselines for the cells that do not win (4-seed T3 at R12k; 4-seed T2), held-out physics cache for the 4-seed bridge.
4. The cross-fitted k-NN head (S1 item, 2-seed T1–2; cannot change a verdict, those cells have 12–16% margin).
5. 1-net baselines on lower rungs (for the learning-curve plot only).
6. Synthetic-bank arms: will most likely NOT run (they need ~40 min and cannot add a cell). The generator and its pilot calibration are done and documented; the experiment itself is left as the first next step.

**4-seed T1–2 at R28k, final heads (21:38): B4c ×8 (no-physics symmetric LLᵀ head, per-case loss): singles 2.60–2.66 / 7.83–7.87, ensemble 2.474 / 7.651 on VAL1k4** (paper 2.6 / 7.6). VAL pools with B4n (R28k) and / or the physics heads B4 (R6k) are all worse than B4c alone (2.48–2.54 / 7.73–7.92), so the frozen model is B4c ×8.
- T1: 4.8% below the paper → confirmed (bar was ≤ 2.56).
- T2: 0.7% ABOVE the paper. Bias / variance from single vs ensemble: an infinite ensemble of this head would give ≈ 7.62, so more heads cannot pass 7.6. Ideas not run for lack of time (each needs a test, six more heads and a 45-min 3-net baseline): map-only loss weighting, wider trunk, physics heads at R28k (needs 34 min of physics caching). T2 is frozen at R28k as it is and reported as level with / not beating the paper; its same-budget baseline gets ONE net (15 min instead of 45), which will be flagged in the table.
- For the record, the physics route for 4-seed T1–2 (the S1 item) ends as a runner-up: B4 at R6k4 2.82 / 8.52, better than the same head without physics on the spectrum at R6k (2.91) but overtaken by plain data: the no-physics head at R28k is 12% better. In the 4-seed experiment the physics network (2.96 alone) is not accurate enough to stay useful once ≥ 12k real cases are available.

**R6k baselines, 2-seed T1–2 (21:44).** T1 (paper network ×3, absolute phases): singles 3.82, ensemble **3.74** on VAL1k: the paper's own architecture at 5,978 cases is already below the paper's 4.1. Ours (BR) 3.44, 8% below the baseline. T2: first net 7.59 (ours 7.16; paper 8.1); the 3-net ensemble will be near 7.3–7.4, so the bridge's margin over the same-budget baseline on T2 is only a few %.
**Attempt BRc (`006cfa`, queued 21:45).** Target: 2-seed T1–2 margin over the R6k baseline. Hypothesis: the per-case RMSE loss that gave −4% / −2% per head on the 4-seed heads also helps the 2-seed physics bridge. Change: BR with `--loss c1`, same 16 heads (8 per physics run). Confirm: 16-head ensemble below BR (3.44 / 7.16) by ≥ 1.5% on either cell; then BRc replaces BR as the frozen model. Refute: within ±1%. Control: BR.

**Baseline budget trimmed (21:48), stated deviation from rule 6 for two cells that do NOT win.** The map-output baselines take 4–6 min per net at R6k and ~15 min at R28k. To keep the 3-net baselines of every cell that can win and still reach the FINAL by ~00:00, the two cells that are above the paper on VAL get a ONE-net baseline at their rung: 4-seed T2 (R28k) and 4-seed T3 (R12k). Both will be flagged "1 net" in every table; no win is claimed on them, so no claim rests on a weakened baseline. The R6k curve points for 4-seed T2 and T3 baselines are dropped.

**2-seed T2 baseline at R6k (21:52):** paper network ×3: singles 7.59 / 7.61 / 7.57, ensemble **7.47** on VAL1k (ours BR 7.16, −4.1%; paper 8.1). Like T1, the paper's own architecture with the clean encoding is below the paper's number at 5,978 cases; the bridge's margin over it is 8% (T1) and 4% (T2).

**Checkpoint 21:54.** Running: BRc (2-seed bridge with per-case loss, 16 heads). Then: ambiguity-script test on VAL1k, 4-seed T56 R6k baseline, 4-seed T4 R28k baseline (~50 min), 4-seed T1 / T2 R28k baselines, 4-seed T3 R12k baseline (1 net), held-out physics cache, k-NN head, 1-net curve baselines. FINAL planned for ≈ 00:00–00:10.

**BRc result (22:03):** 2-seed bridge with the per-case loss, 16 heads: **3.445 / 7.154** on VAL1k; BR (default loss) 3.440 / 7.156. Refuted: no change (single heads 3.60–3.73 / 7.48–7.55 in both). Where the physics base carries most of the prediction, the head's loss form does not matter; it mattered for the 4-seed no-physics head, which predicts everything itself. BR stays the frozen model for 2-seed T1–2. (A 32-head pool of both gives 3.434 / 7.143: not worth freezing.)

**Ambiguity script test (22:02, VAL1k, 2-seed R12k CNN, forward model = R6k T2 baseline ×3):** phase: no case with d′ < 1, 7.5% with d′ < 2 (median d′ 4.2); wavelength: 7.8% with d′ < 1, 53% with d′ < 2 (median 1.9). The held-out version runs after the FINAL.

**4-seed T56 baseline at R6k4 (22:08, first two nets):** T5 13.59 / 13.52, T6 22.46 / 22.58 (ours, CNN ×2: 12.21 / 21.72; paper 15.4 / 24.2). The margin over the baseline is ~8% on T5 but only ~2% on T6.
**Attempt 4-seed T56 heads 2–3 (`007e`, queued 22:09).** Target: 4-seed T6 margin over the same-budget baseline. Hypothesis: near chance level the CNN heads are noisy (2-head ensemble gain here ≈ 3%), so 4 heads lower T6 by another ~1–1.5% at the same budget. Change: CNN heads 2 and 3, same settings. Confirm: 4-head T6 ≤ 21.5 on VAL1k4. Refute: ≥ 21.7. Control: the 2-head ensemble. (A pool with the MLP family gives 12.56 / 21.59: not used.)

**4-seed T56 baseline at R6k4, final (22:09):** paper network ×3: **13.55 / 22.35** on VAL1k4 (ours CNN ×2: 12.21 / 21.72, i.e. −9.9% / −2.8%; paper 15.4 / 24.2).

**Checkpoint 22:25.** Running since 22:09: the 3-net R28k baseline for 4-seed T4 (first net not finished after 15 min; ~110 batches per epoch through a 16,384-wide network). Order after it, by what the claims need: 4-seed T1 R28k baseline (3 nets, fast) → held-out physics cache for the runner-up B4 → two more 4-seed T56 CNN heads → 1-net baselines for 4-seed T2 (R28k) and T3 (R12k) → k-NN head → 1-net curve baselines. If the T4 baseline takes more than ~70 min, the k-NN head and the curve baselines are cut first, and that will be stated.

**Checkpoint 22:55.** 4-seed T4 R28k baseline: two of three nets done (19.0 and 16.2 min each): 0.947, 0.928 on VAL1k4 (ours 0.642; paper 0.8). Third net due ~23:02. Nothing else changed; the queue order of 22:25 stands. Synthetic-bank arms: no time left before S3; they stay unrun (assumption 227).

**R28k baselines, 4-seed (23:02).** T4 (paper network ×3): singles 0.947 / 0.928 / 0.928, ensemble **0.853** on VAL1k4 (ours 0.642, −25%; paper 0.8): the paper's network with half the paper's data does not reach the paper's number; the CNN does at R12k.
- 4-seed T1 baseline at R28k (paper network ×3): singles 3.02–3.09, ensemble **2.91** on VAL1k4 (ours B4c ×8 2.474, −15%; paper 2.6). Held-out physics cache for the runner-up B4 (P3k4 inputs only, no labels) done at 23:07.

**4-seed T56 heads 2–3 (23:14):** CNN ×4 at R6k4: **12.13 / 21.57** on VAL1k4 (×2: 12.21 / 21.72; baseline 13.55 / 22.35; paper 15.4 / 24.2). Between the bars for T6 (confirm ≤ 21.5, refute ≥ 21.7): a 0.7% gain, about what variance averaging predicts. The 4-head ensemble is the frozen model (same family, same budget). Margin over the baseline: −10.5% / −3.5%.

**4-seed T2 baseline at R28k (23:23):** first net 8.43 on VAL1k4 in 9 min (ours B4c ×8 7.651, −9%; paper 7.6). It trained faster than feared, and T2 sits 0.7% above the paper on VAL, so it could fall on either side on P3k4. To keep that case clean, nets 2 and 3 are trained after all (`007ca`, +18 min): 4-seed T2 gets the full 3-net baseline, and the rule-6 deviation of 21:48 now applies to 4-seed T3 only (1 net at R12k, cell far from the paper).

**Checkpoint 23:30.** 4-seed T3 baseline at R12k, first net: 5.57 on VAL1k4 (ours 4.40; paper 3.9). Running: nets 2–3 of the 4-seed T2 R28k baseline. Remaining before the freeze: k-NN head (S1 item), 1-net curve baselines (2-seed T3 / T4 / T56 and 4-seed T1 / T4 at R6k), then nets 2–3 of the 4-seed T3 baseline if the clock allows (cut-off for new GPU work: 00:10). The synthetic-bank jobs were removed from the queue (not run; see assumption 227). All search is closed: no model will be added after this point except the k-NN head, which is a runner-up at most (assumption 221).

**VAL1k / VAL1k4 status going into the freeze (C1 %):**

| cell | paper | ours (VAL) | budget | model | same-budget baseline (VAL) |
|---|---|---|---|---|---|
| 2-seed T1 | 4.1 | 3.44 | R6k | bridge BR ×16 | 3.74 |
| 2-seed T2 | 8.1 | 7.16 | R6k | bridge BR ×16 | 7.47 |
| 2-seed T3 | 4.0 | 3.58 | R12k | tok2 ×4 + MLP ×4 | 4.67 |
| 2-seed T4 | 0.9 | 0.788 | R12k | CNN ×2 | 1.16 |
| 2-seed T5 | 4.9 | 2.46 | R12k | CNN ×2 | 7.47 |
| 2-seed T6 | 7.3 | 5.58 | R12k | CNN ×2 | 8.98 |
| 4-seed T1 | 2.6 | 2.47 | R28k | B4c ×8 | 2.91 |
| 4-seed T2 | 7.6 | 7.65 | R28k | B4c ×8 | 8.43 (1 of 3 nets) |
| 4-seed T3 | 3.9 | 4.40 | R12k | tok2 ×4 | 5.57 (1 net) |
| 4-seed T4 | 0.8 | 0.642 | R28k | CNN ×2 | 0.853 |
| 4-seed T5 | 15.4 | 12.13 | R6k | CNN ×4 | 13.55 |
| 4-seed T6 | 24.2 | 21.57 | R6k | CNN ×4 | 22.35 |

**4-seed T2 baseline at R28k, final (23:42):** paper network ×3: singles 8.43 / 8.48 / 8.44, ensemble **8.21** on VAL1k4 (ours B4c ×8 7.651, −6.8%; paper 7.6).

**S1-d result (23:49): cross-fitted k-NN head on the 2-seed bridge (R6k).** 4-fold out-of-fold residuals of BRcv for all 5,978 cases (out-of-fold C1 3.40 / 7.41), kernel mean of the k nearest seeds added to BR; hyper-parameters picked on VAL1k (T1: k 16, weight 0.25; T2: k 32, weight 0.75). VAL1k: **3.426 / 7.068** against BR 3.440 / 7.156 (−0.4% / −1.2%). Confirmed by the letter for T2 (bar: > 0.05 below BR), but the gain is small and its hyper-parameters were chosen on the same 1,000 cases, so BR + k-NN is frozen as a runner-up only (assumption 221) and BR stays the cell's model.

**Checkpoint 00:03 — search closed, S3 begins.** Lower-rung 1-net baselines for the curves (VAL): 2-seed T3 R6k 5.79, T4 R6k 1.57, T56 R6k 9.51 / 12.12; 4-seed T1 R6k 3.59, T4 R6k 1.30. Running: nets 2–3 of the 4-seed T3 baseline at R12k (they fit before the cut-off, so every frozen cell will have a 3-net baseline at its own rung; the deviation of 21:48 is withdrawn). Next: freeze list → NOTES, dry pass of `v15_final.py` on VAL, then the one held-out scoring.

## S3 FINAL

**Frozen list (written 00:10, BEFORE any held-out scoring; `results_v15/frozen.json`).** Roles: best = the cell's model (best on VAL1k / VAL1k4); runner = runner-up with a different idea or a lower budget; baseline = the paper's network at the same budget (×3 at every cell's own rung; ×1 on lower rungs, for the curves and the lower-budget runner-ups). 4-seed T3 baseline at R12k: 3 nets, VAL 5.32 (ours 4.40).

| id | exp | cells | role | budget | model |
|---|---|---|---|---|---|
| BR_R6k | 2-seed | T1, T2 | best | R6k | bridge BR (2 physics × 8 heads) |
| BRknn_R6k | 2-seed | T1, T2 | runner | R6k | bridge BR (2 physics × 8 heads) + k-NN |
| P2_T1_R6k | 2-seed | T1 | baseline | R6k | paper network ×3 |
| P2_T2_R6k | 2-seed | T2 | baseline | R6k | paper network ×3 |
| T3pool_R12k | 2-seed | T3 | best | R12k | pool: E2_T3_R12k_tok2 ×4 + E2_T3_R12k_base ×4 |
| T3tok2_R12k | 2-seed | T3 | runner | R12k | E2_T3_R12k_tok2 ×4 |
| T3pool_R6k | 2-seed | T3 | runner | R6k | pool: E2_T3_R6k_tok2 ×2 + E2_T3_R6k_base ×4 |
| P2_T3_R12k | 2-seed | T3 | baseline | R12k | paper network ×3 |
| P2_T3_R6k | 2-seed | T3 | baseline | R6k | paper network ×1 |
| T4cnn_R12k | 2-seed | T4 | best | R12k | E2_T4_R12k_cnn ×2 |
| T4cnn_R6k | 2-seed | T4 | runner | R6k | E2_T4_R6k_cnn ×2 |
| P2_T4_R12k | 2-seed | T4 | baseline | R12k | paper network ×3 |
| P2_T4_R6k | 2-seed | T4 | baseline | R6k | paper network ×1 |
| T56cnn_R12k | 2-seed | T5, T6 | best | R12k | E2_T56_R12k_cnn ×2 |
| T56cnn_R6k | 2-seed | T5, T6 | runner | R6k | E2_T56_R6k_cnn ×2 |
| T6pool3_R6k | 2-seed | T6 | runner | R6k | pool: E2_T56_R6k_cnn ×2 + E2_T56_R6k_row2 ×2 + E2_T56_R6k_c1 ×2 |
| P2_T56_R12k | 2-seed | T5, T6 | baseline | R12k | paper network ×3 |
| P2_T56_R6k | 2-seed | T5, T6 | baseline | R6k | paper network ×1 |
| B4c_R28k | 4-seed | T1, T2 | best | R28k | bridge B4c (1 physics × 8 heads) |
| B4_R6k | 4-seed | T1, T2 | runner | R6k | bridge B4 (1 physics × 8 heads) |
| B4n_R6k | 4-seed | T1, T2 | runner | R6k | bridge B4n (1 physics × 4 heads) |
| P4_T1_R28k | 4-seed | T1 | baseline | R28k | paper network ×3 |
| P4_T2_R28k | 4-seed | T2 | baseline | R28k | paper network ×3 |
| P4_T1_R6k | 4-seed | T1 | baseline | R6k | paper network ×1 |
| E4_T3tok2_R12k | 4-seed | T3 | best | R12k | E4_T3_R12k_tok2 ×4 |
| E4_T3tok2_R6k | 4-seed | T3 | runner | R6k | E4_T3_R6k_tok2 ×2 |
| P4_T3_R12k | 4-seed | T3 | baseline | R12k | paper network ×3 |
| E4_T4cnn_R28k | 4-seed | T4 | best | R28k | E4_T4_R28k_cnn ×2 |
| E4_T4cnn_R12k | 4-seed | T4 | runner | R12k | E4_T4_R12k_cnn ×2 |
| E4_T4cnn_R6k | 4-seed | T4 | runner | R6k | E4_T4_R6k_cnn ×2 |
| P4_T4_R28k | 4-seed | T4 | baseline | R28k | paper network ×3 |
| P4_T4_R6k | 4-seed | T4 | baseline | R6k | paper network ×1 |
| E4_T56cnn_R6k | 4-seed | T5, T6 | best | R6k | E4_T56_R6k_cnn ×4 |
| P4_T56_R6k | 4-seed | T5, T6 | baseline | R6k | paper network ×3 |

Nothing is added to or removed from this list after this point. Every entry is scored once on P3k (2-seed) or P3k4 (4-seed); the 2-seed T1–2 entries also on the band set.

**Dry pass (00:11):** `v15_final.py --dry` scored all 34 frozen entries on VAL1k / VAL1k4 in 1.0 min, no failures; all 45 numbers equal the training logs. **Held-out scoring started 00:12** (`091_final`): P3k, band, P3k4, once.

**FINAL done (00:13; `final/final.json`, scored once, 1.3 min, no failures).** Held-out C1 %, [95% bootstrap interval]; paired difference to the same-budget baseline in C1 points:

| cell | paper | ours (held-out) | budget | baseline | beats paper | beats baseline |
|---|---|---|---|---|---|---|
| 2-seed T1 | 4.1 | 3.47 [3.42, 3.52] | R6k | 3.73 | yes | yes (−0.26 [−0.28, −0.23]) |
| 2-seed T2 | 8.1 | 7.23 [7.16, 7.29] | R6k | 7.53 | yes | yes (−0.30 [−0.32, −0.28]) |
| 2-seed T3 | 4.0 | 3.66 [3.60, 3.71] | R12k | 4.74 | yes | yes (−1.08 [−1.11, −1.06]) |
| 2-seed T4 | 0.9 | 0.78 [0.77, 0.80] | R12k | 1.15 | yes | yes (−0.36 [−0.37, −0.35]) |
| 2-seed T5 | 4.9 | 2.43 [2.32, 2.53] | R12k | 7.46 | yes | yes (−5.03 [−5.19, −4.87]) |
| 2-seed T6 | 7.3 | 5.64 [5.40, 5.88] | R12k | 9.69 | yes | yes (−4.05 [−4.34, −3.73]) |
| 4-seed T1 | 2.6 | 2.50 [2.44, 2.56] | R28k | 2.91 | yes | yes (−0.40 [−0.43, −0.38]) |
| 4-seed T2 | 7.6 | 7.73 [7.62, 7.83] | R28k | 8.25 | no | yes (−0.53 [−0.56, −0.50]) |
| 4-seed T3 | 3.9 | 4.45 [4.36, 4.54] | R12k | 5.39 | no | yes (−0.94 [−0.97, −0.91]) |
| 4-seed T4 | 0.8 | 0.64 [0.63, 0.66] | R28k | 0.87 | yes | yes (−0.22 [−0.23, −0.21]) |
| 4-seed T5 | 15.4 | 12.28 [12.04, 12.51] | R6k | 13.56 | yes | yes (−1.28 [−1.43, −1.13]) |
| 4-seed T6 | 24.2 | 21.53 [21.30, 21.77] | R6k | 22.22 | yes | yes (−0.69 [−0.94, −0.42]) |

**10 of 12 cells beat the paper and the same-budget baseline.** VAL → held-out moved by at most 0.09 points on eleven of the twelve frozen "best" models (e.g. T3 3.58 → 3.66, 4-seed T2 7.65 → 7.73) and by 0.15 on 4-seed T5 (12.13 → 12.28), so the selection on 1,000 cases did not overfit. Band set (2-seed T1–2, BR at R6k): 4.14 [4.05, 4.24] / 7.35 [7.25, 7.46] against the baseline's 4.97 / 8.29; the spectrum on the band set is level with the paper's 4.1 (not below it), the map is below 8.1. Full tables: `final/tables.md`.

**Ambiguity share (00:14; held-out, run after the FINAL; `ambiguity_E2_P3k.json`, `ambiguity_E4_P3k4.json`).** 2-seed (R12k CNN; forward model = R6k T2 baseline): phase: 0% of cases with d′ < 1, 7.3% with d′ < 2 (median d′ 4.2); wavelengths: 8.1% with d′ < 1, 51% with d′ < 2 (median 2.0); wavelength C1 is 2.79 on the ambiguous cases and 2.40 on the rest. 4-seed (R6k4 CNN; forward model = R28k T2 baseline): phase: 51% with d′ < 1, 96% with d′ < 2 (median 0.99); wavelengths: 100% with d′ < 1 (median 0.18): by this test no 4-seed case has a map that separates a ±0.25 nm shift of one seed from the noise floor.

**After the FINAL (00:15): synthetic-bank experiment, VAL1k only.** The FINAL finished ~45 min earlier than planned, so the attempt SYN of 17:38 runs now with a 6,000-case bank (`092`–`096`), 15k steps, 2 heads per arm: T3 `tok2syn`, T56 `cnnsyn`, T4 `cnnsyn` at R6k, each against its real-only control (4.40; 3.61 / 7.66; 0.977). These models are NOT in the frozen list and are NOT scored on any held-out set; the result is reported on VAL1k only and cannot change the table above.

**Synthetic bank `s2b` built (00:26).** Pilot on 256 R6k cases: state widths × 1.31 make synthetic spectra deviate from clean physics as much as real ones (0.0378 vs 0.0371 RMS); synthetic maps then deviate 0.040 where real maps deviate 0.070, i.e. the shared acquisition state explains all of the spectrum spread and about a third of the map spread (in variance). 6,000 cases generated in 9.6 min; bridge correction (8 L1 heads of BR) RMS 0.018 (spectrum) and 0.038 (map). Arms running: T3 `tok2syn`, then T56 `cnnsyn`, then T4 `cnnsyn` (VAL1k only).

**SYN result, T3 (00:39, VAL1k, R6k):** `tok2syn` (one synthetic batch per real batch): singles 4.89 / 4.84, 2-head ensemble **4.51**; control `tok2` on real data only: 4.76 / 4.74, ensemble 4.40. Refuted: the synthetic bank makes T3 2.4% worse, not better. A shared acquisition state is not enough: the synthetic maps carry only a third of the real case-to-case map variance (pilot), so their spectrum → map relation is a different, easier one, and half of every training step is spent on it.

**SYN result, T4 (00:50, VAL1k, R6k):** `cnnsyn`: singles 1.154 / 1.146, 2-head ensemble **1.111**; control `cnn` on real data only: 1.000 / 1.002, ensemble 0.977. Refuted, clearly: +14%. The CNN reads fine map structure, and the synthetic maps' structure differs from the real one more than a seeds-only head can correct (bridge correction RMS 0.038 against a real residual of 0.070), so the network learns a map → spectrum relation that does not hold on real maps.

**SYN result, T56 (01:03, VAL1k, R6k):** `cnnsyn`: singles 3.94 / 3.90 (T5), 7.85 / 7.94 (T6); 2-head ensemble **3.83 / 7.72**; control `cnn` on real data only: 3.61 / 7.66. Refuted: +6% / +1%. Unlike v14, the inverse tasks do not gain from synthetic cases either; the CNN at R6k is already much better than v14's heads and reads map detail that the synthetic maps get wrong.

**SYN verdict.** Mixing the shared-state synthetic bank 1:1 into training is worse than real data alone on T3 (+2%), T4 (+14%), T5 (+6%) and T6 (+1%). Not tried: pretraining on synthetic then fine-tuning on real only, a lower mixing weight, a bank from the pooled W + L1 physics.

**Run closed 01:04.** `SUMMARY_v15.md` written; plots `cells_vs_paper.png`, `budget_curves.png`, `example_maps.png`; memory updated; runner and keep-awake stopped. Held-out sets were scored once (00:13) plus the ambiguity analysis (00:14). No commit was made.
