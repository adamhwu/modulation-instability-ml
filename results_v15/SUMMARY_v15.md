# v15 summary — beating the paper's 12 cells with fewer real cases

Run window 2026-12-05 15:42 → 2026-12-06 01:42. Held-out sets scored once, at 00:13 (`final/final.json`).

**Result: 10 of the 12 cells beat both the paper's number and the same-budget baseline on held-out data, using 5,978 to 28,500 real cases against the paper's ~57,000.** All six 2-seed cells win with at most 11,956 cases. The two misses are 4-seed seeds → map (7.73 vs 7.6) and 4-seed spectrum → map (4.45 vs 3.9).

| cell | paper (57k) | ours (held-out) | budget used | same-budget baseline | beats paper? | beats baseline? |
|---|---|---|---|---|---|---|
| 2-seed 1 Seeds → spectrum | 4.1 | **3.47** [3.42, 3.52] | R6k (5,978) | 3.73 | yes | yes (−0.26 [−0.28, −0.23]) |
| 2-seed 2 Seeds → map | 8.1 | **7.23** [7.16, 7.29] | R6k (5,978) | 7.53 | yes | yes (−0.30 [−0.32, −0.28]) |
| 2-seed 3 Spectrum → map | 4.0 | **3.66** [3.60, 3.71] | R12k (11,956) | 4.74 | yes | yes (−1.08 [−1.11, −1.06]) |
| 2-seed 4 Map → spectrum | 0.9 | **0.78** [0.77, 0.80] | R12k (11,956) | 1.15 | yes | yes (−0.36 [−0.37, −0.35]) |
| 2-seed 5 Map → wavelengths | 4.9 | **2.43** [2.32, 2.53] | R12k (11,956) | 7.46 | yes | yes (−5.03 [−5.19, −4.87]) |
| 2-seed 6 Map → phase (÷360°) | 7.3 | **5.64** [5.40, 5.88] | R12k (11,956) | 9.69 | yes | yes (−4.05 [−4.34, −3.73]) |
| 4-seed 1 Seeds → spectrum | 2.6 | **2.50** [2.44, 2.56] | R28k (28,500) | 2.91 | yes | yes (−0.40 [−0.43, −0.38]) |
| 4-seed 2 Seeds → map | 7.6 | 7.73 [7.62, 7.83] | R28k (28,500) | 8.25 | no | yes (−0.53 [−0.56, −0.50]) |
| 4-seed 3 Spectrum → map | 3.9 | 4.45 [4.36, 4.54] | R12k (11,956) | 5.39 | no | yes (−0.94 [−0.97, −0.91]) |
| 4-seed 4 Map → spectrum | 0.8 | **0.64** [0.63, 0.66] | R28k (28,500) | 0.87 | yes | yes (−0.22 [−0.23, −0.21]) |
| 4-seed 5 Map → wavelengths | 15.4 | **12.28** [12.04, 12.51] | R6k (5,978) | 13.56 | yes | yes (−1.28 [−1.43, −1.13]) |
| 4-seed 6 Map → phase (÷360°) | 24.2 | **21.53** [21.30, 21.77] | R6k (5,978) | 22.22 | yes | yes (−0.69 [−0.94, −0.42]) |

How to read it:
- C1 in %, as in the paper (per-case error, averaged; phase ÷ 360°). Square brackets are 95% bootstrap intervals. "Ours" is the one model per cell frozen on VAL1k / VAL1k4 before the held-out sets were opened (list in `NOTES_v15.md`, 00:10). Held-out sets: P3k (2-seed) and P3k4 (4-seed), 3,000 cases each.
- Same-budget baseline: the paper's network (SI widths) with the clean encoding, 3 nets averaged, trained on the same rung. "Beats baseline" means the paired bootstrap interval of (ours − baseline) lies below zero.
- Clean track throughout: no case index or time, drift held at its training average, seeds as sorted wavelengths + absolute phases.
- VAL and held-out agree: the twelve frozen models moved by 0.00–0.09 points between VAL and held-out, except 4-seed task 5 (12.13 → 12.28).

Four things to keep in mind before quoting the table:
1. **The paper's numbers come from the paper's own test split**, ours from P3k / P3k4 of the same data. As in v13–v14, "beats the paper" compares across test sets.
2. **2-seed tasks 1–2: the paper's own network already beats the paper's number at 5,978 cases** (3.73 and 7.53) once it gets the clean encoding and a 3-net average. The bridge's own contribution there is the 0.26 and 0.30 points over that baseline.
3. **4-seed tasks 5–6 are near chance for everyone.** A constant prediction scores about 15 / 25, which is the paper's 15.4 / 24.2. Our 12.28 / 21.53 beat the baseline by a clear but small margin; the map does not determine four seeds (ambiguity section below).
4. **Band set (2-seed tasks 1–2, extrapolation):** 4.14 [4.05, 4.24] and 7.35 [7.25, 7.46], against the baseline's 4.97 and 8.29. The spectrum is level with the paper's 4.1 there, not below it.

## What worked, per cell

[brief] = asked for in the brief; [agent] = my addition. VAL = VAL1k / VAL1k4.

**2-seed T1–2, seeds → spectrum / map (R6k).** [brief] The v14 clean bridge retrained on R6k: two v9 physics networks with a residual head, LLᵀ maps, seed-exchange symmetry, 16 heads. [brief] The cross-fitted k-NN head on top gives 3.46 / 7.15 on P3k (bridge alone 3.47 / 7.23): a real but small gain on the map, none on the band set; kept as a runner-up.

**2-seed T3, spectrum → map (R12k).** [agent] `tok2`: a transformer over the 82 spectrum bins in which each bin emits one row of L, and the map is LLᵀ (valid by construction). It beats the v14 MLP head by 5% per head at R6k and 6% at R12k. The task is variance-limited, so four heads and a pool with the MLP family add more: the frozen model is tok2 ×4 + MLP ×4.

**2-seed T4, map → spectrum (R12k).** [agent] A 2-D CNN on the 82×82 map with a per-case RMSE loss. Per head it is 36% better than the v14 head (64 map PCs + MLP). The PCs were the bottleneck: 256 PCs gave −13%, a transformer over map rows −21%, the CNN −36%. Two heads suffice (they agree closely).

**2-seed T5–6, map → wavelengths / phase (R12k).** [agent] Two changes. (i) A loss in the metric's own form, |wavelength error| + circular |phase error|: with the unchanged MLP, wavelength error fell 37% per head. (ii) The same CNN as for T4: a further −18% / −11%. Doubling the data then removed another 32% / 27%.

**4-seed T1, seeds → spectrum (R28k).** [agent] The symmetric LLᵀ head over all 24 seed orderings, without physics, trained with a per-case loss (`B4c`, 8 heads). The per-case loss gave −4% per head here (it gave nothing on the 2-seed physics bridge). This cell needed the top rung: 2.91 → 2.74 → 2.58 on VAL along the ladder, 2.47 with the per-case loss.

**4-seed T4, map → spectrum (R28k).** The same CNN. VAL 0.92 → 0.78 → 0.64 along the ladder.

**4-seed T5–6 (R6k).** The same CNN and loss, 4 heads.

## What failed, and why

- **4-seed T2, seeds → map: 7.73 vs 7.6.** The no-physics head's ensemble limit at R28k is about 7.62 on VAL (from single-head vs ensemble error), so more heads cannot pass the paper. Untested ideas: map-only loss weighting, a wider trunk.
- **4-seed T3, spectrum → map: 4.45 vs 3.9.** Doubling the data moved single heads only 6% (13% in the 2-seed experiment). I stopped the cell at R12k: R28k was projected at ~3.95–4.0.
- **4-seed physics (the S1 item).** The 2-seed physics with four seed pulses, fine-tuned 4,000 steps (25 min), scores 2.96 / 8.85 alone on VAL. The bridge on it reaches 2.83 / 8.59 on P3k4 at R6k; the same head without physics 2.91 / 8.49. So the physics helps the spectrum by 3% at R6k and not the map, and from 12k cases on the plain head overtakes it.
- **Per-case RMSE loss for the T3 / T4 MLP heads and for the 2-seed bridge:** no change (4.99 vs 4.98; 1.57 vs 1.57; 3.445 / 7.154 vs 3.440 / 7.156).
- **U-Net for T3** (spectrum outer grid → map): 15% behind the MLP head at 5,000 steps; stopped there.
- **Row transformer:** behind the CNN on T4 (1.24 vs 1.00) and T5 (4.55 vs 3.61), close on T6 (7.79 vs 7.66).
- **Synthetic bank with a shared acquisition state:** worse than real data alone on T3, T4, T5 and T6 (section below).
- **Not run:** a wider CNN; the 4-seed MLP-loss and row-transformer arms; learning-curve points at 2,989 cases for the MLP heads (GPU time went to the 4-seed cells).

## Learning curves for the cells that climbed

VAL C1 %, best family per rung; baseline = paper network (3 nets; *italic* = 1 net). Plot: `budget_curves.png`.

| cell | paper | R6k: ours / baseline | R12k: ours / baseline | R28k: ours / baseline |
|---|---|---|---|---|
| 2-seed T3 | 4.0 | 4.18 / *5.79* | **3.58** / 4.67 | – |
| 2-seed T4 | 0.9 | 0.98 / *1.57* | **0.79** / 1.16 | – |
| 2-seed T5 | 4.9 | **3.61** / *9.51* | **2.46** / 7.47 | – |
| 2-seed T6 | 7.3 | 7.31 / *12.12* | **5.58** / 8.98 | – |
| 4-seed T1 | 2.6 | 2.82 / *3.59* | 2.74 / – | **2.47** / 2.91 |
| 4-seed T2 | 7.6 | 8.44 / – | 8.18 / – | 7.65 / 8.21 |
| 4-seed T3 | 3.9 | 4.86 / – | 4.40 / 5.32 | – |
| 4-seed T4 | 0.8 | 0.92 / *1.30* | **0.78** / – | **0.64** / 0.85 |

Bold = below the paper on VAL. (2-seed T4 also has a point at 2,989 cases: 1.23.)

Lower-budget runner-ups on held-out data, for the "how few cases" question:
- 2-seed T5 already beats the paper at R6k: 3.62 [3.47, 3.76] (1-net baseline 9.58).
- 2-seed T6 at R6k is level with the paper: 7.30 [7.02, 7.58] (pool of CNN, row transformer and MLP).
- 4-seed T4 at R12k is at the paper: 0.78 [0.76, 0.80] (no R12k baseline was trained).
- 2-seed T3 and T4 at R6k do not reach it: 4.28 and 0.97.

## Ambiguity share for tasks 5–6

Question per case: could the measured map tell the model's own answer from a nearby rival? d′ = |map difference| ÷ noise along that direction; noise = VAL residuals of a seeds → map network. A case is ambiguous when its closest rival has d′ < 1. Rivals: one seed's phase moved by 45°…315°; one seed's wavelength moved by ±0.25 or ±0.5 nm. Computed on the held-out sets after the FINAL.

| | phase: d′ < 1 | phase: d′ < 2 | wavelength: d′ < 1 | wavelength: d′ < 2 |
|---|---|---|---|---|
| 2-seed (P3k) | 0% | 7.3% | 8.1% | 51% |
| 4-seed (P3k4) | 51% | 96% | 100% | 100% |

In the 2-seed experiment almost every case is resolvable; the ambiguous 8% have a wavelength error of 2.79% against 2.40% for the rest. In the 4-seed experiment the map does not separate a ±0.25 nm shift of one seed from the noise floor in any case, which is why all models sit near chance there. The share is an upper estimate: the forward network's own error counts as noise.

## Synthetic data with a shared acquisition state (run after the FINAL, VAL1k only)

The FINAL finished about 45 minutes early, so the synthetic-data lever from the brief ran afterwards. These models are not in the frozen list and were never scored on held-out data; the numbers are VAL1k only.

Bank [agent design on the brief's requirement]: 6,000 synthetic 2-seed cases. Each is the L1 physics run with one acquisition state for all 1,024 shots (pump power, seed power, input noise, and a trace offset and gain inside the detector), then corrected by the R6k bridge heads, so spectrum and map share shots, state and model. State widths were calibrated on 256 R6k cases until synthetic spectra spread as much as real ones.

| task (R6k, 2 heads) | real data only | real + synthetic | change |
|---|---|---|---|
| T3 spectrum → map (tok2) | 4.40 | 4.51 | +2% (worse) |
| T4 map → spectrum (CNN) | 0.977 | 1.111 | +14% (worse) |
| T5 map → wavelengths (CNN) | 3.61 | 3.83 | +6% (worse) |
| T6 map → phase (CNN) | 7.66 | 7.72 | +1% (worse) |

**Refuted on all four cells: mixing in the synthetic bank does not help, and it hurts the map → spectrum task most.** The pilot shows the likely reason. With the state matched to the real spectrum spread, synthetic maps deviate from clean physics by 0.040 RMS where real maps deviate by 0.070: the shared state reproduces about a third of the real case-to-case map variance. The rest is map structure the physics does not produce, so the synthetic spectrum–map relation is a different one. Unlike v14, the inverse tasks did not gain either; the CNN at R6k is already far better than v14's heads and now reads map detail the synthetic maps get wrong. Only one mixing weight (1.0) and no pretrain-then-fine-tune schedule were tried.

## Deviations from the brief

- **S1 order.** The 4-seed physics and bridge ran at 19:57–20:55, after the first search round, not inside S1. The cross-fitted k-NN head ran at 23:42.
- **Shortened arms.** Search arms after 16:55 ran 15,000 steps, not 30,000. The U-Net was stopped at 5,000 steps.
- **Ladder decisions.** Where an architecture had only one rung of data, the move up was justified by its gap, its bias / variance split and a sibling cell's curve (each written in NOTES before the run). 4-seed T2 did not qualify to climb on its own curve; it is at R28k because the same network serves T1.
- **Synthetic-bank arms ran after the FINAL**, on VAL1k only (they did not fit before it).
- **Budget table.** 2-seed models use at most 11,956 real cases, 4-seed models at most 28,500, plus the 1,000 selection cases of each experiment.

## Files

- `NOTES_v15.md`: every attempt with hypothesis, change, bar and result; checkpoints; the frozen list.
- `final/tables.md`: every frozen model and baseline on P3k, band and P3k4, with paired differences. `final/final.json`, `final/percase_C1.npz`.
- Plots: `cells_vs_paper.png`, `budget_curves.png`, `example_maps.png`.
- Splits: `sets2_v15.npz`, `sets4_v15.npz` (+ `_ids.csv`). Code: `src/v15_*.py`. Assumptions 213–227 in `ASSUMPTIONS.md`.

## Next steps

1. 4-seed T2: map-only loss weight and a wider trunk for the no-physics head at R28k (it is 1.7% from the paper).
2. 2-seed T3 / T4 / T6 at R6k: they miss the paper by 7%, 7% and 0% there. Mixing in the synthetic bank did not help; untested are synthetic pretraining followed by real-only fine-tuning, a lower mixing weight, and a wider CNN.
3. 4-seed T5–6: the ambiguity test says the map lacks the information; a joint map + spectrum input is the obvious test.
