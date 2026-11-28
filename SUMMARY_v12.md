# SUMMARY v12: how much of the best models' error is predictable, and from what

Run 21 Nov 2026, 10:57 → 15:23 (hard stop 18:57). Test (200) and band set (1,000) scored once, in R6, 13:47–13:50. The interrupted v11 run (16–17 Nov) never scored test or band; its pair-floor and drift analyses are reused here.

## Verdict

**1. Is the "unpredictable" part unpredictable?**
- **From the seeds alone, mostly yes.** Two measurements with near-identical inputs differ by a pair floor of 0.044 (spectrum) and 0.062 (map). L1's residual on 15,000 unseen cases is 0.050 / 0.083. Residual models on 15,000 cases recover only part of the gap above the floor: 0.048 / 0.076 remain after seeds-only correction.
- **But most of that floor is not noise.** Two measurements of the same inputs taken at most 10 cases apart differ by only 0.020 (spectrum) and 0.042 (map). The rest is slowly changing acquisition state: trace offset, gain and power, with a ~316-case cycle and slower drift.
- **Part of that state can be recovered online.** The previous five measured residuals recover 7.7% of L1's spectrum residual variance (1.1% of the map). Means of the residuals of cases n−6…n−20 recover another 7.2% (agent addition, G4w, measured after the test scoring). Together that is 22.9% for L1 (29.0% S3, 34.7% LLᵀ, cumulative with the seeds), and L1's online remainder falls to about 0.044.
- **The case's own measurement reveals more still:** 25.5% beyond G4 for the spectrum (diagnostic only).
- **The pump edge is the extreme case.** There, the own measurement explains 42% and the seeds 4%.

**2. Shares of L1's residual mean square** (blocked CV, best residual model; spectrum / map). Each share is a lower bound for what the residual models find; the learning curves are still rising.

| source | spectrum | map | how measured |
|---|---|---|---|
| model deficiency, found (constant bias + seed-learnable) | 0.7% + 7.9% = 8.6% | 1.1% + 11.4% = 12.5% | G1 (k-NN in seed space) |
| model deficiency, possible at most | ≈ 22% | ≈ 39% | residual − seeds-only floor − sampling |
| drift (case index) | 0 into a new period; ≈ 4% inside a period | 0; ≈ 3% | G2 blocked; random-fold G1 − blocked G1 |
| sequence / settling (previous seeds, jump sizes, cycle phase) | 0 | 0 | G3 |
| acquisition state, online (previous 5 residuals) | 7.7% | 1.1% | G4 |
| acquisition state, online (+ windows of earlier residuals) | +7.2% | +1.0% | G4w, agent addition (k-NN+GBT) |
| acquisition state, own measurement (diagnostic) | 25.5% | 2.4% | G5 |
| sampling noise of the physics model (512 shots) | 0.4% | 3.7% | two independent predictions |
| true noise (repeats ≤ 10 cases apart) | ≈ 15% | ≈ 26% | near-time pair floor² / residual mean square |
| unexplained remainder (holds the true noise) | 57.9% | 80.3% | |

S3 and LLᵀ have the same structure.
- **S3** leaves the most seed-learnable error (spectrum 14.3%, map 16.2%).
- **LLᵀ** is the only model whose residual keeps a drift component that trees can interpolate across periods (+7.3%), because it has no drift terms. Its online share is also the largest (G4 10.7%).
- **With the residual windows**, the online remainder falls to 0.0439 (L1), 0.0424 (S3) and 0.0435 (LLᵀ), at or just below the seeds-only pair floor (0.0442).

**3. Did the controls pass?** Yes.
- **Negative control** (Gaussian noise with L1's residual covariance): R² between −0.009 and −0.001 for every model, group and scheme.
- **Permutation null** (20 shuffles for k-NN and GBT, 5 for the MLP; groups G1–G4): every R² ≤ −0.0001. The largest real effect used (G1, 0.080) is far outside it.
- **Injected seed and seed-jump structure:** 75–96% recovered, through the right feature group and not through the others.
- **Injected index drift:** recovered with random folds (k-NN 78–88%, GBT 66–84%). It cannot be extrapolated into a held-out period (blocked G2 goes negative, as designed). Through the previous residuals it is recovered only up to 59%, which matches the limit for averaging five noisy copies.

**4. Did any correction help on held-out data?** Yes, in range and for maps. The test and band sets were scored once.
- **Seeds-only head on L1** (k-NN in seed space, trained on the 15,000 residual cases):
  - test spectrum 0.0499 → **0.0474** (−0.0025 [−0.0037, −0.0011]);
  - test map 0.0835 → **0.0783** (−0.0052 [−0.0060, −0.0043]);
  - band map 0.0798 → 0.0780 (−0.0019 [−0.0022, −0.0015]);
  - band spectrum: no gain (+0.0005 [−0.0000, +0.0010]). A seed-space correction does not extrapolate the spectrum beyond the training seed range.
- **Online campaign head** (separate track; uses each test case's actual predecessors' measurements): test spectrum **0.0445** (−0.0054 [−0.0070, −0.0039]), map 0.0775 (−0.0059).
- **The G4w head (residual windows) was not scored on test.** Its best model finished after the one-time scoring. On a held-out pool block it beats the G4 head: spectrum 0.0444 vs 0.0461, vs 0.0534 uncorrected.
- **Against earlier models:** 0.0474 is the best physics-based seeds-only test spectrum so far (v9 L1 0.0498, v9 16-head bridge 0.0495). The corrected maps beat LLᵀ on test and band but not the bridge (0.0769 / 0.0755).

## What was done

- **Residual pool:** 15,000 non-band cases that no base model saw (40,200 candidates; rng 1212). Their 5 predecessors in acquisition order were added for the online features (50,009 cases predicted).
- **Base models (frozen):** v9 physics L1 and v10 S3 at 512 shots, with an independent noise bank per group of 8 cases, so Monte Carlo errors are independent per case; v5 LLᵀ, mean of 3 seeds. OPTIONAL: the v9 16-head bridge on the pool only (no predecessors, so G1–G3).
- **Residual models:**
  - the brief's three: k-NN in seed space, LightGBM, and a wide MLP (1.2–1.3 M parameters, dropout);
  - two stacked models (agent addition): k-NN first, then GBT or MLP on its out-of-fold remainder.
- **Validation:** random 5-fold and blocked 5-fold (contiguous acquisition blocks, 200-case gap). Blocked is the main scheme.
- **Map residual:** 3,003 off-diagonal elements. k-NN-based models estimate the full residual (fix at 13:12, before any scoring). The 20 principal components alone hold only 36% of it and had capped the map R² at a third of the real value.

## R0: base models on the residual pool

| base | spectrum rms | map rms | sampling noise rms (spec / map) | top-20 map components cover |
|---|---|---|---|---|
| v9 physics L1 | 0.0503 | 0.0826 | 0.0031 / 0.0159 | 36% |
| v10 physics S3 | 0.0506 | 0.0843 | 0.0033 / 0.0218 | 36% |
| v5 LLᵀ (3 seeds) | 0.0540 | 0.0780 | — | 39% |
| v9 16-head bridge (OPTIONAL; pool only, physics statistics at 1,024 shots) | 0.0486 | 0.0761 | not estimated | 39% |

## R2: held-out R² by feature group (best residual model; blocked, random in brackets)

| base | target | G1 seeds | G2 + index | G3 + sequence | G4 + prev. residuals (online) | G4w + windows (online) | G5 + own measurement (diag.) |
|---|---|---|---|---|---|---|---|
| L1 | spectrum | 0.080 knn (0.120) | 0.064 knn+gbt (0.164) | 0.077 knn+gbt (0.161) | 0.157 knn+gbt (0.240) | 0.229 knn+gbt (0.288) | 0.414 knn+gbt (0.467) |
| L1 | map | 0.115 knn (0.145) | 0.113 knn+gbt (0.152) | 0.114 knn+mlp (0.151) | 0.126 knn+gbt (0.163) | 0.136 knn+gbt (0.170) | 0.150 knn+gbt (0.183) |
| S3 | spectrum | 0.143 knn (0.179) | 0.117 knn+gbt (0.227) | 0.132 knn+mlp (0.222) | 0.212 knn+gbt (0.300) | 0.290 knn+gbt (0.343) | 0.442 knn+gbt (0.506) |
| S3 | map | 0.164 knn (0.189) | 0.163 knn+gbt (0.193) | 0.163 knn+gbt (0.192) | 0.172 knn+mlp (0.203) | 0.182 knn+gbt (0.210) | 0.194 knn+gbt (0.223) |
| LLᵀ | spectrum | 0.088 knn+gbt (0.150) | 0.162 knn+gbt (0.291) | 0.162 knn+gbt (0.283) | 0.269 knn+gbt (0.352) | 0.347 knn+gbt (0.396) | 0.501 knn+gbt (0.560) |
| LLᵀ | map | 0.105 knn (0.137) | 0.110 knn+gbt (0.155) | 0.109 knn+gbt (0.151) | 0.130 knn+gbt (0.165) | 0.145 knn+gbt (0.175) | 0.159 knn+gbt (0.192) |
| bridge | spectrum | 0.068 knn (0.110) | 0.046 knn+gbt | 0.058 knn+gbt | — | — | — |
| bridge | map | 0.088 knn (0.120) | 0.089 knn+gbt | 0.089 knn+gbt | — | — | — |

Groups are cumulative. Per-model values and fold ranges (interval = spread over the 5 folds) are in `results_v12/residual_budget.md`. In the variance budget, each group's increment is taken from the monotone envelope.

- **Seed-learnable structure is local in seed space.** k-NN (k ≈ 20) beats GBT alone by up to 3× and the MLP alone by up to 9× (L1 spectrum: 0.080 vs 0.030 vs 0.012). The MLP recovers a smooth injected seed function but not the real one.
- **The case index never transfers into an unseen period** (blocked) for L1 and S3. Inside a period, seeds-only predictions are 0.03–0.06 better (random folds), which is the slow drift.
- **Sequence features add nothing:** no settling after seed jumps, and the ~316-case cycle phase is not usable as a clock.
- **Previous residuals (online) add +0.07 to +0.11 for the spectrum (G4) and +0.01 to +0.02 for the map.** Means of the residuals of cases n−6…n−20 add another +0.07 to +0.08 for the spectrum (G4w). Permutation importance: that window carries most of the online signal, then the residual summaries of lags 2–5 and the previous offset and gain. The jumps and the cycle phase carry nothing.
- **The own measurement (diagnostic) adds +0.23 to +0.26 for the spectrum beyond G4, mostly at the pump edge.**
- **Random vs blocked folds:** random folds are 0.03–0.13 higher at every group. That is the drift shared within a period, which a model can only use when it has data from the same period.

## R3: where it lives

- **Per band:** the seeds explain up to 43% of L1's spectrum residual in the far bands (1565–1567 nm) but only 4–9% in the two bands next to the pump. Those bands hold most of the residual variance and are dominated by acquisition state: the own measurement explains 42% at the pump edge.
- **Map:** R² per band block (full map, G4) is 0.08–0.16. It is highest for pairs within 1558–1563 nm and lowest for pairs involving the far wing (`r2_by_region.png`).
- **Remainder vs floors (L1):**

| | spectrum | map |
|---|---|---|
| after seeds-only correction | 0.0480 | 0.0756 |
| after the online correction (G4; with residual windows G4w) | 0.0459; 0.0439 | 0.0751; 0.0746 |
| seeds-only pair floor | 0.0442 | 0.0623 |
| near-time pair floor | 0.0197 | 0.042 |

## R4: does more data reveal more?

Yes. Seeds-only spectrum R² (k-NN, blocked):

| base | 2k | 5k | 10k | 15k |
|---|---|---|---|---|
| L1 | −0.014 | 0.034 | 0.059 | 0.080 |
| S3 | 0.019 | 0.085 | 0.118 | 0.143 |
| LLᵀ | −0.017 | 0.035 | 0.064 | 0.087 |

Still +0.02 per 5,000 cases at the end, so all predictability numbers are lower bounds.

## R5: consistency

- **The base models partly miss the same things.** Held-out seeds-only corrections of different base models correlate 0.53–0.59 element-wise (G1) and 0.49–0.62 with the online features (G4).
- **Physics vs LLᵀ, seed-learnable error left over** (absolute mean square, ×1e-4):

| | L1 | LLᵀ | S3 |
|---|---|---|---|
| spectrum | 2.0 | 2.6 | 3.7 |
| map | 7.7 | 6.4 | 11.6 |

  L1 leaves less seed structure in the spectrum than LLᵀ but more in the map. The compact S3 leaves the most in both.

## R6: corrections, scored once

**Decisions** (thresholds of the brief, blocked CV, L1):
- **Seeds-only head:** G1 R² 0.080 (spectrum) and 0.115 (map), both above 0.02.
- **Campaign head:** G4 adds 0.077 (spectrum); G3 adds 0.
- **Model choice:** best G1 model = k-NN; best G4 model = k-NN + GBT.
- **Data and checks:** heads trained on all 15,000 pool cases; L1 base = fresh 512-shot predictions. Two dry runs on a held-out pool block passed before the real run (13:47–13:50, 2.1 min).

| model | test spectrum [95% CI] | test map [95% CI] | in-range test (145) spectrum / map | band spectrum [95% CI] | band map [95% CI] |
|---|---|---|---|---|---|
| L1, uncorrected | 0.0499 [0.0474, 0.0525] | 0.0835 [0.0809, 0.0860] | 0.0484 / 0.0844 | 0.0541 [0.0530, 0.0554] | 0.0798 [0.0789, 0.0808] |
| L1 + seeds-only head | **0.0474** [0.0447, 0.0504] | **0.0783** [0.0756, 0.0810] | 0.0452 / 0.0782 | 0.0546 [0.0534, 0.0560] | **0.0780** [0.0770, 0.0790] |
| L1 + campaign head (online track) | **0.0445** [0.0419, 0.0473] | **0.0775** [0.0747, 0.0802] | 0.0423 / 0.0774 | — | — |

Paired differences vs uncorrected L1 [95% bootstrap CI]:

| | spectrum | map | aligned spectrum |
|---|---|---|---|
| seeds head, test | −0.0025 [−0.0037, −0.0011] | −0.0052 [−0.0060, −0.0043] | −0.0025 [−0.0037, −0.0014] |
| seeds head, in-range test | −0.0032 [−0.0046, −0.0018] | −0.0061 [−0.0072, −0.0050] | |
| seeds head, band | +0.0005 [−0.0000, +0.0010] | −0.0019 [−0.0022, −0.0015] | +0.0000 [−0.0004, +0.0005] |
| campaign head, test | −0.0054 [−0.0070, −0.0039] | −0.0059 [−0.0068, −0.0050] | −0.0033 [−0.0046, −0.0019] |
| campaign head, in-range test | −0.0061 [−0.0081, −0.0040] | −0.0069 [−0.0080, −0.0058] | |

- **G4w head on a held-out pool block, not test.** Dry-run mode: 200 pool cases held out with a 200-case gap, heads trained on the rest.

  | | uncorrected | G4 head | G4w head |
  |---|---|---|---|
  | spectrum | 0.0534 | 0.0461 | **0.0444** (−0.0090 [−0.0110, −0.0070] vs uncorrected) |
  | map | 0.0884 | 0.0815 | 0.0811 |

  The G4w head was not scored on test because its best residual model (k-NN+GBT) finished after the one-time scoring. With the models available at 13:17 it added nothing over G4.
- **Projection:** every corrected map had small negative eigenvalues and was projected to the nearest valid correlation matrix before scoring; all scored maps are valid.
- **Offset alignment:** it removes part of the campaign head's spectrum gain (−0.0054 raw vs −0.0033 aligned). Part of what the online head predicts is the case's trace offset, which is what the previous cases reveal.

## Deviations and additions

- **LightGBM 4.7.0 was installed** into the torch Python (no gradient-boosting library was present).
- **"Previous case" = case index n − 1.** The file has no timestamps or sequence markers. Seeds are independent per case, and no fixed-length blocks exist. "Sequence position" = phase of the quasi-periodic ~316-case cycle found in offset, gain and power.
- **Locked predecessors** (test / band set, ~2% per lag) are missing features in R0–R5. In R6 the campaign head sees the actual predecessors. About 5% of predecessors are training cases with in-sample residuals; they are kept in G4 and excluded from the G4w windows.
- **Agent additions:**
  - stacked k-NN + GBT / MLP residual models (k-NN was 2–7× better than GBT and MLP on the seed structure, so per-group "best model" comparisons would have hidden the later groups);
  - G4w (residual windows n−6…n−100);
  - a full-map k-NN stage for the map residual (13:12, before any scoring; the 20 principal components had capped the map R²).
- **Two CPU lanes in parallel slowed both 2.5–6×** (OpenMP contention); from 12:56 the CPU work ran sequentially. As a result the k-NN+GBT G4w units finished after R6, and the G4w head (+0.072 R² over G4 for L1) missed the one-time test scoring. It is reported on a held-out pool block instead.
- **R4 map curves** stay in the 20-component representation (sub-sample units kept no predictions to re-score).
- **OPTIONAL bridge:** run on the 15,000 pool cases only (full-map physics statistics of W and L1 at 1,024 shots, 68 min). No predecessors, so no G4 for the bridge.
- **R1 random-fold controls** were run for the plain models only; the stacked models are blocked-only in R1.

## Next steps

1. **Put the seeds-only k-NN correction on the physics models for good.** Train it on more unseen cases: the learning curve is still rising (+0.02 R² per 5,000 cases), and about 40,000 pool cases are left. It also makes the maps better than LLᵀ.
2. **Give the physics model an acquisition-state input it can infer at prediction time.** The best online summary found is the mean residual (offset, gain, top components) of the last ~20 cases (G4w). Score the G4w campaign head on a fresh held-out set, since it missed this run's test scoring. The own-measurement group (G5) shows how much is there: 25% of the spectrum residual, 42% at the pump edge.
3. **Do not chase drift with the case index:** it never transfers into a new period for L1 or S3. Sequence and settling (seed jumps, cycle phase) carry nothing.
4. **The map residual is high-dimensional and local.** Correct it in full-map form (k-NN or a local LLᵀ head on the residual), not through a few global components.
5. **True noise is the near-time floor** (0.020 spectrum, 0.042 map). A spectrum floor of "≈ 3.5%" is reachable only with acquisition-state information, not from the seeds alone (seeds-only floor 0.044).

## Files

- Code: `src/v12_r0.py` (base predictions), `src/v12_floor.py` (pair floors), `src/v12_lib.py` (features, folds, residual models), `src/v12_r1.py` and `v12_r1_table.py` (controls), `src/v12_r2.py`, `src/v12_mapfix.py`, `src/v12_mapfull.py`, `src/v12_r4.py`, `src/v12_budget.py`, `src/v12_report.py`, `src/v12_plots.py`, `src/v12_bridge_r0.py`, `src/v12_r6.py` (the only v12 code that reads test / band labels).
- Results: `results_v12/residual_budget.md` and `.json`, `NOTES_v12.md`, `r0_summary.json`, `r1_controls.json`, `floor_v12.json`, `r2/` (one JSON + held-out predictions per unit), `final/` (R6).
- Plots: `residual_budget.png`, `controls.png`, `r2_learning_curve.png`, `r2_by_region.png`, `g3_importance.png`.
