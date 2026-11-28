# NOTES v12: how much of the best models' error is predictable, and from what

Run start 10:57 (21 Nov), hard stop 18:57. Rules as before (one GPU job via `src/v12_runner.py`, keep-awake to 19:10, UTF-8, system clock, test/band once in R6). Assumptions 177–187.

## Before R0

- **v11 status:** interrupted after its S0 and the P-long physics run; no test/band scoring (ASSUMPTIONS 177). Its floor and drift analyses are reused here.
- **Library:** LightGBM 4.7.0 installed into the torch Python (no gradient-boosting library was present).
- **No sequence markers in the data.** Seeds are drawn independently per case (lag-1 correlation 0.00). No fixed-length blocks (period search 10–10,000). Offset, gain and total power share a quasi-periodic cycle: periodogram peak 316.5 cases (band 290–370), autocorrelation maxima at 312–324. "Sequence position" = phase of that cycle (ASSUMPTIONS 183).
- **Floors from pairs** (`src/v12_floor.py`, usable non-band pool, 23,634 pairs within 0.06 nm / 0.4 rad):

| | seeds-only floor | 0–3 cases apart | 3–10 | 10–30 | 30–100 | 100–300 | 1k–3k | 10k–30k | 30k–60k |
|---|---|---|---|---|---|---|---|---|---|
| spectrum | 0.0442 [0.0435, 0.0450] | 0.0197 | 0.0196 | 0.0230 | 0.0329 | 0.0382 | 0.0370 | 0.0436 | 0.0504 |
| map | 0.0623 [0.0615, 0.0631] | 0.0401 | 0.0442 | 0.0474 | 0.0548 | 0.0579 | 0.0569 | 0.0622 | 0.0656 |

  Two acquisitions of the same inputs taken within ~10 cases of each other differ by less than half the seeds-only floor in the spectrum (0.020 vs 0.044). Most of the "unpredictable" spectrum floor is acquisition state that changes over tens to hundreds of cases. That state is invisible to a seeds-only model, but recent measurements would reveal it (the G4 question).
- **Smoke test on LLᵀ spectrum residuals** (CPU, before L1 was ready): blocked-CV R², G1 k-NN 0.085, G1 GBT 0.040, G4 GBT 0.186.

## R0 (11:01–11:58): base models and residuals

`src/v12_r0.py`, GPU queue. Residual pool 15,000 of 40,200 candidates; U = 50,009 cases (pool + 5 predecessors each + test + its predecessors + band set; 1,200 locked). LLᵀ and S3 7 min, L1 49 min (22 cases/s at 512 shots). The first try crashed after S3 at a temp-file delete (Windows keeps `np.load` files open); S3's result was already saved, so the later tries skipped it.

| base (residual pool, 512 shots) | spectrum rms | map rms (3,003 off-diag) | bias rms spec / map | MC noise rms spec / map | MC share spec / map | top-20 map PCs cover |
|---|---|---|---|---|---|---|
| L1 (v9 physics) | 0.0503 | 0.0826 | 0.0041 / 0.0089 | 0.0031 / 0.0159 | 0.4% / 3.7% | 36.3% |
| S3 (v10 physics) | 0.0506 | 0.0843 | 0.0037 / 0.0088 | 0.0033 / 0.0218 | 0.4% / 6.7% | 35.8% |
| LLᵀ (v5, 3 seeds) | 0.0540 | 0.0780 | 0.0038 / 0.0030 | — | — | 39.2% |

The pool numbers match the earlier val/test scoring (L1 test spectrum 0.0498). The map residual is high-dimensional: 20 components hold only about a third of it, which caps the PCA-based map R². The rest is spread over many components, like estimation noise in the measured correlations.

## R1 (11:58–12:16): validate the method on L1's spectrum residuals

`src/v12_r1.py` (GPU lane: k-NN, MLP, k-NN+MLP; CPU lane: GBT, k-NN+GBT), summary `src/v12_r1_table.py` → `results_v12/r1_controls.json`.

**Negative control (Gaussian noise with L1's 82 × 82 residual covariance): passes.** Every model, group and scheme gives held-out R² between −0.009 and −0.001 (GBT −0.002 to −0.001, k-NN −0.002 to −0.001, MLP −0.008 to −0.003, stacked −0.009 to −0.002). Slightly negative = the cost of fitting noise; nothing leaks.

**Positive controls (recovered / injected variance, injected at 5 / 10 / 20 %): pass, through the right group.**

| injected | group, folds | k-NN | GBT | MLP | k-NN+GBT | k-NN+MLP |
|---|---|---|---|---|---|---|
| (a) smooth function of the seeds | G1, blocked | 0.88 / 0.90 / 0.93 | 0.88 / 0.92 / 0.94 | 0.77 / 0.89 / 0.93 | 0.89 / 0.91 / 0.94 | 0.89 / 0.91 / 0.95 |
| (c) seed jump into the case | G3, blocked | — | 0.91 / 0.93 / 0.96 | 0.85 / 0.86 / 0.88 | 0.93 / 0.89 / 0.93 | 0.75 / 0.79 / 0.81 |
| (c) same, without jump features | G2, blocked | 0.01 / 0.04 / 0.05 | 0.05 / 0.07 / 0.06 | (MLP baseline unstable) | −0.06 / 0.03 / 0.07 | −0.05 / −0.03 / 0.13 |
| (b) smooth function of the case index | G2, random | 0.78 / 0.84 / 0.88 | 0.66 / 0.77 / 0.84 | 0.04 / 0.12 / 0.16 | | |
| (b) same, seeds only | G1, random | −0.01 / −0.03 / −0.04 | −0.06 / −0.05 / −0.03 | −0.03 / −0.05 / −0.05 | | |
| (b) same | G2, blocked | −0.85 / −0.80 / −0.81 | −0.64 / −0.49 / −0.36 | 0.09 / −0.53 / −0.92 | −0.19 / −0.22 / −0.27 | −0.33 / −0.68 / −1.55 |
| (b) same, via previous residuals | G4, blocked | | −0.03 / 0.05 / 0.14 | 0.08 / 0.37 / 0.59 | −0.11 / 0.01 / 0.14 | 0.02 / 0.30 / 0.55 |

Reading:
- Seed and sequence structure is recovered at 75–96% through the group that carries it and not through the others.
- A pure function of the case index is recovered through the index only when the held-out cases lie inside the training period (random folds; the MLP fails there, as MLPs do on fast 1-D functions). Under blocked folds the index cannot be extrapolated into an unseen period, and using it makes things worse. This is the design of the blocked scheme, not a failure.
- The online route to drift (G4) recovers it only partly. The previous residuals carry the injected drift buried in the full residual, and the best possible recovery from 5 such noisy copies is about p/(p + 1/5) = 20 / 33 / 50%. The MLP reaches 8 / 37 / 59% and the trees less.
- **So G4 numbers are lower bounds on drift-type predictability.**
- MLP: weak on the real seed structure (G1 blocked 0.006 vs k-NN 0.082) although it recovers the smooth injected one; the real seed structure is local in seed space (best k = 20).

## R2 (12:10 →): predictability by feature group

`src/v12_r2.py`; GPU lane (k-NN, MLP, k-NN+MLP) and CPU lane (GBT, k-NN+GBT). Full tables with fold ranges in `residual_budget.md`. Best held-out R² per group (blocked folds; random in brackets), as of 13:05:

| base | target | G1 seeds | G2 + index | G3 + sequence | G4 + previous residuals | G4w + windows | G5 + own measurement (diag.) |
|---|---|---|---|---|---|---|---|
| L1 | spectrum | 0.080 k-NN (0.119) | 0.064 (0.126) | 0.077 (0.121) | **0.157** k-NN+GBT (0.177) | 0.156 (0.189) | 0.414 (0.432) |
| L1 | map | 0.042 k-NN (0.053) | 0.040 (0.054) | 0.041 (0.053) | 0.053 (0.064) | 0.053 (0.065) | 0.077 (0.080) |
| S3 | spectrum | **0.143** k-NN (0.176) | 0.117 (0.188) | 0.132 (0.178) | 0.212 (0.239) | 0.225 (0.251) | 0.442 |
| S3 | map | 0.065 (0.074) | 0.064 (0.074) | 0.064 (0.073) | 0.073 (0.082) | 0.075 (0.084) | 0.095 |
| LLᵀ | spectrum | 0.087 (0.149) | 0.054 (0.230) | 0.094 (0.179) | 0.204 (0.251) | 0.222 (0.262) | 0.424 (0.457) |
| LLᵀ | map | 0.042 (0.056) | 0.026 (0.064) | 0.041 (0.058) | 0.058 (0.073) | 0.061 (0.074) | 0.079 (0.092) |

- **Seeds (G1):** every base model leaves seed-learnable structure that 15,000 unseen cases reveal. It is local in seed space (k-NN with k ≈ 20 beats GBT and MLP by 2–7×). S3 leaves the most (0.143).
- **Case index (G2):** adds nothing under blocked folds (drift does not extrapolate into a new period). Under random folds it adds up to +0.08 (LLᵀ), the slow drift between periods. Even seeds alone score 0.03–0.06 higher under random folds, because neighbours from the same period share its state.
- **Sequence (G3, previous seeds, jumps, cycle phase):** nothing beyond G1 for any model. There is no settling effect after seed jumps.
- **Previous residuals (G4, online):** +0.06 to +0.12 for the spectrum, +0.01 for the map. Windows of earlier residuals (G4w) add another +0.00 to +0.02.
- **Own measurement (G5, diagnostic):** +0.20 to +0.26 for the spectrum. Most of the remaining spectrum residual is the case's own acquisition state (trace offset, gain, power), visible only in its own measurement.
- **Map residual:** much less predictable from anything (0.04–0.10). The top 20 components hold only 36–39% of it.
- Permutation null (20 shuffles k-NN, 5 MLP; GBT pending): all R² between −0.008 and −0.001.

**Map fix at 13:12 (ASSUMPTIONS 193).** The map R² above was measured through the top 20 principal components of L1's map residual, which hold only 36% of it. k-NN on the full 3,003-element map residual (seeds only, blocked) gives L1 0.115 (not 0.042), S3 0.164, LLᵀ 0.105. The seed-dependent map error is local (particular pixel pairs) and lies outside the global components. All k-NN-based units were re-scored with the full-map k-NN stage (exact folds and k; `src/v12_mapfix.py`). Map results below use it; GBT and MLP alone stay component-based (lower bounds).

## R3 (budget) and R5 (consistency), first pass 13:17

`src/v12_budget.py` → `residual_budget.json`, `src/v12_report.py` → `residual_budget.md`. Blocked folds, best model per group, monotone envelope; shares of the residual mean square.

| | bias | G1 seeds | G2 index | G3 sequence | G4 prev. residuals (online) | G5 own measurement (diag.) | sampling | remainder | remainder rms seeds-only / online | floors seeds-only / repeats ≤ 10 apart |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 spectrum | 0.7% | 7.9% | 0 | 0 | 7.7% | 25.5% | 0.4% | 57.9% | 0.0480 / 0.0459 | 0.0442 / 0.0197 |
| S3 spectrum | 0.5% | 14.3% | 0 | 0 | 6.8% | 22.8% | 0.4% | 55.1% | 0.0466 / 0.0447 | |
| LLᵀ spectrum | 0.5% | 8.8% | 7.3% | 0 | 4.1% | 21.9% | — | 57.3% | 0.0515 / 0.0481 | |
| L1 map | 1.1% | 11.4% | 0 | 0 | 1.1% | 2.4% | 3.7% | 80.3% | 0.0756 / 0.0751 | 0.0623 / 0.0422 |
| S3 map | 1.1% | 16.2% | 0 | 0 | 0.8% | 2.2% | 6.7% | 73.0% | 0.0735 / 0.0731 | |
| LLᵀ map | 0.1% | 10.5% | 0.5% | 0 | 1.1% | 2.1% | — | 85.7% | 0.0737 / 0.0730 | |

- LLᵀ's index increment under blocked folds (+7.3%) is real drift that trees interpolate across the gap. LLᵀ has no drift terms; L1 and S3 carry learned drift splines, so their residual drift is already small.
- **Against the floors.** With seeds only, L1's spectrum residual (0.0503) is 77% floor (0.0442²/0.0503²) and at most ~22% model deficiency. 8.6% was found (bias + G1), and the learning curve is still rising (R4). Repeats ≤ 10 cases apart differ only by 0.0197, i.e. 15% of L1's residual mean square is fast noise. The rest of the seeds-only floor is acquisition state that drifts over tens to thousands of cases: 7.7% is recoverable online from the previous five residuals, and a further 25.5% only from the case's own measurement.
- **Maps.** The seeds-only map floor is 57% of L1's map residual. 11.4% is seed-learnable (found), almost nothing comes online (+1.1%), and 3.7% is L1's own sampling noise at 512 shots.

**R5.** The held-out seeds-only corrections of different base models correlate 0.53–0.59 element-wise (G1) and 0.49–0.62 (G4); per-case sizes 0.30–0.48. The base models partly miss the same structure.
**Physics vs LLᵀ (G1, seeds-only learnable error in absolute units):**
- **Spectrum:** L1 2.0e-4, LLᵀ 2.6e-4, S3 3.7e-4. L1 leaves less seed-learnable spectrum error than LLᵀ; the compact S3 leaves the most.
- **Maps:** L1 7.7e-4, LLᵀ 6.4e-4, S3 11.6e-4. Both physics models leave more seed-learnable map error than LLᵀ.

## R4: learning curve

Seeds-only predictability keeps rising with residual-pool size for every base model (k-NN, blocked CV within nested random subsets; spectrum R² at 2k / 5k / 10k / 15k):
- L1: −0.014 / 0.034 / 0.059 / 0.080
- S3: 0.019 / 0.085 / 0.118 / 0.143
- LLᵀ: −0.017 / 0.035 / 0.064 / 0.087

Map (20-component representation; the subsets were not re-scored with the full-map stage): L1 0.004 / 0.023 / 0.034 / 0.042. None is saturated at 15,000 (each step from 10k to 15k still adds +0.02), so **the measured seed-predictability is a lower bound**. G3 tracks G1 at every size; MLP stays near zero until 10–15k.

## R6: corrections, scored once (13:47–13:50)

**Decisions** (blocked CV, L1, from `residual_budget.json` at 13:17):
- **Seeds-only head:** G1 = 0.080 (spectrum) and 0.115 (map), both above 0.02. k-NN in seed space (k chosen on the inner split) on all 15,000 pool cases.
- **Campaign head:** G4 adds 0.077 for the spectrum (G3 adds 0); k-NN + GBT on the G4 features.
- **G4w head (agent addition):** not built, since it adds nothing over G4 (−0.001).

Dry runs on a held-out pool block (no locked labels) at 12:09 and 13:46 passed. The real scoring is guarded to require a dry run newer than the budget.

**Results:** test 200 / in-range test 145 / band set 1,000. L1 = fresh 512-shot predictions.

| model | test spectrum [95% CI] | test map [95% CI] | in-range spectrum / map | band spectrum | band map |
|---|---|---|---|---|---|
| L1 (uncorrected) | 0.0499 [0.0474, 0.0525] | 0.0835 [0.0809, 0.0860] | 0.0484 / 0.0844 | 0.0541 | 0.0798 |
| L1 + seeds-only head (k-NN) | **0.0474** [0.0447, 0.0504] | **0.0783** [0.0756, 0.0810] | 0.0452 / 0.0782 | 0.0546 | **0.0780** |
| L1 + campaign head (G4, k-NN+GBT; separate track) | **0.0445** [0.0419, 0.0473] | **0.0775** [0.0747, 0.0802] | 0.0423 / 0.0774 | — | — |

Paired differences vs uncorrected L1:

| | spectrum | map |
|---|---|---|
| seeds head, test | −0.0025 [−0.0037, −0.0011] | −0.0052 [−0.0060, −0.0043] |
| seeds head, in-range test | −0.0032 [−0.0046, −0.0018] | −0.0061 [−0.0072, −0.0050] |
| seeds head, band | +0.0005 [−0.0000, +0.0010] | −0.0019 [−0.0022, −0.0015] |
| campaign head, test | −0.0054 [−0.0070, −0.0039] | −0.0059 [−0.0068, −0.0050] |
| campaign head, in-range test | −0.0061 [−0.0081, −0.0040] | −0.0069 [−0.0080, −0.0058] |

Offset-aligned spectrum: seeds head −0.0025, campaign −0.0033 (test).

- **Projection:** every corrected map had small negative eigenvalues and was projected to the nearest valid correlation matrix (eigenvalues clipped at 1e-6, unit diagonal restored). All scored maps are valid.
- **Against earlier references** (same test / band sets):
  - Seeds-only, L1 + k-NN head has the best physics-based test spectrum so far: 0.0474, vs v9 L1 0.0498 and the v9 16-head bridge 0.0495.
  - Its test map (0.0783) beats LLᵀ (0.0815), and its band map (0.0780) beats LLᵀ (0.0819) and L1 (0.0791), but not the bridge (0.0769 / 0.0755).
  - The seed-space head does not extrapolate the spectrum to the band set (+0.0005, interval touching zero) but still improves band maps.

**Permutation null complete (13:42–13:53, CPU):** GBT 20 shuffles × G1–G4: mean −0.0007 to −0.0010, max −0.0001. k-NN 20 × G1–G2: max −0.0009. MLP 5 × G1–G4: max −0.0036. Nothing in the null comes near the real effects (≥ 0.04).

## G4w with the stacked GBT (finished 14:04, after R6)

The k-NN + GBT G4w units finished after the one-time scoring, because the CPU lane had been slowed by contention. **Residual windows add much more than the other G4w models had shown:**

| | G4 (prev. 5 residuals) | G4w (+ windows n−6…n−20, n−21…n−100) | gain |
|---|---|---|---|
| L1 spectrum | 0.157 | **0.229** [0.149, 0.277] | +0.072 |
| S3 spectrum | 0.212 | **0.290** [0.212, 0.343] | +0.078 |
| LLᵀ spectrum | 0.269 | **0.347** [0.209, 0.442] | +0.078 |
| L1 / S3 / LLᵀ map | 0.126 / 0.172 / 0.130 | 0.136 / 0.182 / 0.145 | +0.01 |

- **Importance (L1, k-NN+GBT G4w):** the window n−6…n−20 is the largest online contributor (R² drop 0.159 when shuffled; seeds 0.150, previous 5 residuals 0.005–0.014, window 21–100 0.007). Averaging ~12 earlier residuals estimates the acquisition state far better than five single noisy ones, as the positive control predicted.
- **Remainder:** the L1 online remainder drops to about 0.044, the level of the seeds-only pair floor.
- **Not on test.** The test set had been scored once by then with the decisions of 13:17, when the best available G4w model added nothing over G4.
- **Held-out pool block instead** (dry-run mode, 200 pool cases held out with a 200-case gap; no locked labels): spectrum 0.0534 uncorrected → 0.0461 with the G4 head → **0.0444 with the G4w head** (−0.0090 [−0.0110, −0.0070] vs base); map 0.0884 → 0.0811. File: `results_v12/final_dryrun/results_final_dry3_G4w.json`.

## OPTIONAL bridge (pool only)

v9 16-head bridge on the 15,000 pool cases: W_s0 and L1_s0 statistics at 1,024 shots (independent banks per group of 8), 68 min; no predecessors, so G1–G3 only.
- **Residual:** spectrum 0.0486, map 0.0761 (its test scoring was 0.0495 / 0.0769).
- **Seed-learnable (blocked):** spectrum 0.068 (k-NN; random 0.110), map 0.088 (full-map k-NN).
- **Index and sequence:** add nothing.
- **Compared with L1:** the bridge leaves less seed-learnable error than L1 (0.080 / 0.115). Its LLᵀ heads already take part of it, but not all.

## Final budget (15:01, all units)

The R3 table above is the 13:17 preview. Final changes:
- **LLᵀ spectrum** (its stacked GBT units finished later): G4 10.7% (was 4.1%), G5 23.0%, remainder 49.7%; online remainder rms 0.0461. LLᵀ map: G4 2.0%, G5 2.9%.
- **G4w** (k-NN+GBT) adds 7.1% (L1), 7.7% (S3), 7.7% (LLᵀ) of the spectrum mean square on top of G4. Online remainder rms 0.0439 / 0.0424 / 0.0435, at or below the seeds-only pair floor (0.0442). Maps +1.0–1.5%.
- **Bridge** (pool only): spectrum G1 6.8%, map G1 8.8%; G2 and G3 add nothing.
- **Random-fold stacked GBT** (L1 spectrum): G1 0.120, G2 0.164, G4 0.240, G4w 0.288, G5 0.467. These are 0.03–0.13 above blocked at every group: the drift shared within a period.

Files: `residual_budget.md` / `.json`, plots `residual_budget.png`, `controls.png`, `r2_learning_curve.png`, `r2_by_region.png`, `g3_importance.png`.

## End

All compute finished 15:23 (R4 GBT extras for S3 / LLT last); report and plots regenerated; runner, CPU chains and keep-awake stopped at 15:23. Nothing was dropped: the OPTIONAL bridge ran on the pool only (no predecessors).
