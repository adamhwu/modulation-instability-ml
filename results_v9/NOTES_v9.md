# v9 live notes

Started 2026-11-15 23:48:08 (system clock). **Hard stop 2026-11-16 07:48:08.**
The pasted brief was cut off after the METRICS list (twice). Run plan reconstructed from its goal line and the v7/v8 next-step lists; see ASSUMPTIONS 154.

1. Bridge: LLᵀ heads on W (and on J = W + trace shift, and on the v6 pooled network as the control), to beat the v6 bridge (`sum_seeds` on P: test 0.0563 / 0.0816, band 0.0626 / 0.0816).
2. Physics stages from J_s0, trace shift always on, carry-forward rule from the brief:
   S1 branch unfrozen + spectrum-slope loss → S2 sinc pulses + one-sided ASE → S3 richer detector → S4 registered targets → S5 finer drift.
3. Consolidation: seeds 1 and 2 of the final physics configuration; J, JS, JE and W seed 1 (val only so far) in the single final scoring.
OPTIONAL: 10% training data (≈6,000 cases) for physics and LLᵀ. SPARE: the v6 open item (under-trained LLᵀ comparison).

Metrics for every model: raw and offset-aligned RMSE (`src/v9_common.py`: per case the shift within ±1.5 px, grid 0.05, that best matches the predicted to the measured mean spectrum, applied to the predicted spectrum and map), map skill, VRMSE, validity, pattern correlation.

## Setup (23:48–00:00)

- Keep-awake until 08:00, queue runner `src/v9_runner.py` (deadline 07:25).
- Check of the aligned metric on J_s0 (val): spec 0.0591 → 0.0549 aligned, map 0.1005 → 0.1013 aligned (the interpolation softens the map slightly; the train-mean predictor goes 0.1012 → 0.1026). Fitted shifts 0.9 px RMS.
- New code: `src/v9_common.py`, `v9_bridge.py`, `v9_chain.py`; options in `train_v7.py` (arm V9) and `v7_common.py`. CPU smoke test of all options together passed.
- Queue: caches of W_s0, J_s0, JS_s0 (1,024 shots, the v6 noise seeds) → 12 bridge jobs (3 physics bases × sum/llt × with/without drift input, 3 head seeds each) → physics chain.

## Goal 1 — bridge heads (00:06– )

Caches of W_s0, J_s0, JS_s0 done 00:06. Head runs take ~0.8 min each (best step 250–1,000, as every LLᵀ on 2,989 cases).

First val results (70 cases; 3 heads per configuration):

| configuration | single head (mean of 3): spec / map | ensemble of the 3: spec / map | ensemble aligned spec / map | pattern |
|---|---|---|---|---|
| sum_seeds on P_s0 (= v6 bridge recipe, control) | 0.0566 / 0.0869 | 0.0547 / 0.0836 | 0.0505 / 0.0837 | 0.560 |
| llt_seeds on P_s0 | 0.0560 / 0.0869 | 0.0541 / 0.0834 | 0.0499 / 0.0834 | 0.564 |
| sum_seeds on W_s0 | 0.0556 / 0.0868 | 0.0537 / 0.0834 | 0.0496 / 0.0834 | 0.564 |
| sum_seeds + index input, on P_s0 | 0.0548 / 0.0847 | 0.0517 / 0.0800 | 0.0479 / 0.0803 | 0.607 |
| llt_seeds + index input, on P_s0 | 0.0556 / 0.0848 | 0.0531 / 0.0809 | 0.0492 / 0.0816 | 0.595 |

- A single head on W equals the v6 bridge on val. **Averaging heads is what helps** (−0.0033 map with three), and the case index in the head helps as much again (ensemble 0.0800).
- `sum` and `llt` heads are equal; the `llt` jobs on W and J were dropped (00:20) to save 10 minutes. Five more heads (seeds 3–7) queued for `sum_seeds` with and without the index input on W and J.

**00:30 problem found and fixed: cache name collision.** v6 already has a run called `J_s0` (its joint arm) with cached statistics, so the cache step skipped v8's `J_s0` and the "heads on J" jobs read the v6 file (val spectrum 0.120 instead of 0.059). Found in the dry run of the final scoring. Fix: v7/v8/v9 runs are cached under the prefix `r7_` (`C9.cpath`); the W and JS caches were renamed, the 18 files of the invalid J heads deleted, the remaining J head jobs removed. Heads will be put on the final model of the physics chain instead (it carries the trace shift). W and JS caches were checked against the training-time val predictions (0.0588 / 0.1019 and 0.0582 / 0.1007: identical).

**00:29 dry run of `src/v9_final.py`** (val in place of test, 24 training cases in place of band; no test or band labels): 14 entries, no failures; raw and aligned numbers, ensembles and paired differences all produced.

**00:36 eight-head ensembles on W_s0 (val):**

| configuration | heads | single head (mean): spec / map | ensemble: spec / map | ensemble aligned | pattern |
|---|---|---|---|---|---|
| sum_seeds on W_s0 | 8 | 0.0558 / 0.0861 | 0.0536 / **0.0824** | 0.0493 / 0.0823 | 0.578 |
| sum_seeds + index input on W_s0 | 8 | 0.0549 / 0.0851 | 0.0524 / **0.0810** | 0.0483 / 0.0812 | 0.596 |

Going from 3 to 8 heads gives another −0.001. The 3-head index-aware ensemble on P_s0 (0.0800) was a lucky draw of seeds; with 8 heads on W it is 0.0810.

## Goal 2 — physics chain (00:36– ), `src/v9_chain.py`, base J_s0 (val map skill +0.0150, spec 0.0591)

**00:56 S1 (branch unfrozen at 0.3 × its v5 learning rate + spectrum-slope loss), from J_s0, 3,000 steps — KEPT.**
Val (70 cases, 1,024 shots, best step 2700): spec **0.0544** (J 0.0591), map **0.0946** (J 0.1005), **map skill +0.1276** (J +0.0150); case-to-case std 0.0405, phase sensitivity 0.0413, idler flip ratio 0.84 (v7 targets 0.075, 0.072, 1). Stable: median gradient norm 17.5, no skipped steps, 0.36 s/step, 11.5 GB.
- The largest gain of any physics change in v5–v9, in maps and spectrum together. The val spectrum is now below the LLᵀ reference's (0.0550–0.0576).
- Still improving at the end (val map at 512 shots: 0.0972 at step 1500, 0.0950 at step 3000). Train/val gap is opening (train map 0.0904, spec 0.0473), so memorising has started but has not turned val yet.
- Consequence: every later stage also trains the branch further, so "stage beats its base" no longer isolates the stage's change. Added a control: `S1c_s0` = S1 continued for 4,000 steps with nothing else changed (same length as S2), queued right after the chain. The carry-forward rule is applied as written (against the last kept state); the summary will say which kept stages also beat the control.
- Final physics model = best val map skill among the chain's last kept state and the control (`src/v9_post.py`). Seeds 1 and 2 of that configuration are trained from J_s0 for the same total number of steps (capped at 8,000).

**01:23 S2 (paper inputs: sinc-shaped pump and seeds, input noise 20 dB lower outside 1544.5–1557.5 nm), from S1, 4,000 steps — KEPT.**
Val (best step 3900): spec **0.0508**, map **0.0899**, **map skill +0.2112** (S1 +0.1276); case-to-case std 0.049, phase sensitivity 0.055, flip ratio 0.77. Stable (median gradient norm 20, no skipped steps).
- The switch of pulse shape cost almost nothing: val went 0.0662 / 0.1041 at step 0 back to 0.0597 / 0.0964 within 100 steps.
- For comparison on val: single LLᵀ 0.0561 / 0.0862, 8-head bridge on W 0.0536 / 0.0824. The physics spectrum is now the best of all models on val; its map is 0.004 behind a single LLᵀ.
- Still improving at the last step. How much of the +0.084 is the paper inputs and how much is 4,000 more steps: the control `S1c_s0` (same steps, no change) runs after the chain.

**Plan change (01:25).** After the chain: control S1c → `L1_s0` (the chain's last kept state + 4,000 steps on the 2,989 cases) → heads on the best physics model → seeds 1, 2 of its configuration (from J_s0, 8,000 steps) → OPTIONAL: `T6K_s0` (the chain's last kept state + 4,000 steps on 5,970 cases; compares with L1) → OPTIONAL: heads on W with 5,970 cases. The OPTIONAL items are last and are dropped first if the clock runs short.

**01:44 S3 (richer detector: learned 9-tap response after the shift + uniform shift component), from S2, 3,000 steps — KEPT.**
Val (best step 2900): spec **0.0500**, map **0.0888**, **map skill +0.2316** (S2 +0.2112); case-to-case std 0.054, phase sensitivity 0.064 (data 0.072), flip ratio 0.90. Stable.
- During the stage val at 512 shots stayed near 0.091 until step 2000 while the training map error fell 0.0856 → 0.0822 (memorising), then val moved again to 0.0893 at step 3000.
- The seed-structure metrics v7 could not move are now close to the data: phase sensitivity 0.028 (v7 BASE) → 0.064, flip ratio 0.37 → 0.90, case-to-case std 0.026 → 0.054 (target 0.075). They came with better maps this time, not worse.

**02:05 S4 (training targets registered: each training case's offset against the S3 model removed; RMS fitted shift 0.52 px), from S3, 3,000 steps — NOT kept.**
Training error fell quickly (spec 0.050 → 0.033, map 0.089 → 0.077) but val never beat the starting state (0.0929 at step 500, 0.090–0.091 after; start 0.0893 at 512 shots). Best-on-val state = step 0 = S3 itself, gain 0. Registering the targets to the model's own prediction makes them easier to fit and does not transfer to raw val data. `S4_s0` = `S3_s0`; not scored separately.

**02:26 S5 (finer drift: 96-knot splines of the case index on pump power and detector gain), from S3, 3,000 steps — KEPT.**
Val (best step 3000 = last): spec **0.0498**, map **0.0879**, **map skill +0.2456** (S3 +0.2316); case-to-case std 0.057, phase sensitivity 0.069 (data 0.072), flip ratio 0.85.
- Val at 512 shots sat at 0.090–0.091 through step 2000 and improved only in the last third, when the learning rate decays. The same happened in S3. Gains now come at low learning rate; at the full rate the branch memorises (training map error 0.078, val 0.090).

**Chain result:** S1 kept (+0.113), S2 kept (+0.084), S3 kept (+0.020), S4 not kept (0.000), S5 kept (+0.014). Final chain model `S5_s0`: options branch, sinc, ase1, det, drift; loss WS. Val 0.0498 / 0.0879 against J_s0 0.0591 / 0.1005, single LLᵀ 0.0561 / 0.0862, 8-head bridge on W 0.0536 / 0.0824.

**Queue after the chain (02:27):** control S1c (S1 + 4,000 steps, nothing else) → `L1_s0` (S5 + 4,000 steps, restored: gains come late in a stage, and it is the fair comparison for the 10% run) → heads on the best physics model → seeds 2 and 1 (from J_s0, all kept options at once, 8,000 steps) → OPTIONAL `T6K_s0` (S5 + 4,000 steps on 5,970 cases). **Dropped for time: the OPTIONAL bridge heads trained on 5,970 cases, and the SPARE v6 item.**

**02:53 control `S1c_s0` (S1 continued for 4,000 steps, nothing else changed).** Val (best step 3800): spec 0.0511, map 0.0906, map skill **+0.2002**; phase sensitivity 0.055, flip ratio 0.81.
- S2 with the paper inputs and the same 4,000 steps: 0.0508 / 0.0899, +0.2112. **Of S2's +0.084, about +0.073 is 4,000 more training steps of the branch; the paper inputs add about +0.011** (one seed each, so that difference is within what a seed can do).
- The same caveat applies to S3 (+0.020) and S5 (+0.014): they have no matched control, and both gained only in their last, low-learning-rate third. What is established is that the unfrozen branch with the trace shift keeps improving for about 10,000 steps; the individual later changes are small at best.

**03:21 `L1_s0` (S5 continued for 4,000 steps on the 2,989 cases).** Val (best step 3800): spec 0.0495, map 0.0877, map skill **+0.2495** (S5 +0.2456); case-to-case std 0.062, phase sensitivity 0.075 (data 0.072), flip ratio 0.62. Training error went to 0.032 / 0.072: the branch memorises, val still crept forward in the low-learning-rate phase.
**Final physics model = `L1_s0`** (best val map skill among S5_s0 +0.2456, S1c_s0 +0.2002, L1_s0 +0.2495; `final_base.json`). Total 17,000 steps since J_s0. Its configuration for the extra seeds: all five kept options at once from J_s0, loss WS, 8,000 steps (cap).

## Goal 1, second part — heads on the final physics model (03:21–03:41)

Val, 8 heads each:

| configuration | single head (mean): spec / map | ensemble: spec / map | ensemble aligned | map skill | pattern |
|---|---|---|---|---|---|
| physics L1_s0 alone | 0.0495 / 0.0877 | | 0.0449 / 0.0883 | +0.249 | 0.522 |
| heads on W_s0 | 0.0558 / 0.0861 | 0.0536 / 0.0824 | 0.0493 / 0.0823 | +0.338 | 0.578 |
| heads on L1_s0 | 0.0497 / 0.0841 | 0.0493 / 0.0834 | 0.0444 / 0.0836 | +0.321 | 0.564 |
| **16 heads: W + L1** | | **0.0491 / 0.0808** | 0.0447 / 0.0806 | +0.363 | 0.604 |
| heads + index input on W_s0 | 0.0549 / 0.0851 | 0.0524 / 0.0810 | 0.0483 / 0.0812 | +0.360 | 0.596 |
| heads + index input on L1_s0 | 0.0490 / 0.0837 | 0.0482 / 0.0829 | 0.0441 / 0.0834 | +0.330 | 0.570 |
| **16 heads + index input: W + L1** | | **0.0480 / 0.0796** | 0.0442 / 0.0797 | +0.382 | 0.619 |

- A single head on L1 is better than a single head on W in both outputs (0.0497 / 0.0841 vs 0.0558 / 0.0861): for the first time the physics improves the LLᵀ map in range, not only the spectrum.
- Heads on L1 are more alike (they lean on the same physics map), so averaging them gains less (0.0841 → 0.0834) than on W (0.0861 → 0.0824). Mixing the two sets gives the best map and keeps L1's spectrum.
- Chosen on val for the final: the 16-head mixes, without and with the index input (`mix_W_L1_s0`, `mix_dr_W_L1_s0`). All head ensembles and every single head are scored too.

## Goal 3 — consolidation (03:41– )

**04:36 `V9F_s2`** (seed 2 of the final configuration: branch, sinc, ase1, det, drift all on at once from J_s0, loss WS, 8,000 steps). Val (best step 7700): spec 0.0489, map 0.0887, map skill **+0.2334**; phase sensitivity 0.062, flip ratio 0.89. Stable (median gradient norm 19, no skipped steps).
The chain result reproduces with another seed and without the stage-by-stage path: +0.233 in 8,000 steps against +0.246 (S5, 13,000 steps) and +0.250 (L1, 17,000 steps).

**05:30 `V9F_s1`** (seed 1, same configuration and length as `V9F_s2`). Val (best step 7500): spec 0.0493, map 0.0891, map skill **+0.2255**; phase sensitivity 0.061, flip ratio 0.66.
Final physics configuration on val, three runs: `L1_s0` (chain, 17,000 steps) 0.0495 / 0.0877 / +0.250; `V9F_s1` 0.0493 / 0.0891 / +0.226; `V9F_s2` 0.0489 / 0.0887 / +0.233. Spread between the two 8,000-step seeds: 0.0004 in map RMSE.

**05:31 OPTIONAL `T6K_s0` started** (S5 + 4,000 steps on 5,970 cases); the clock allows it (final scoring queued right behind it, expected 05:58–06:27).

**05:58 OPTIONAL `T6K_s0`** (S5 continued for 4,000 steps on 5,970 training cases = 10% of the pool). Val (best step 3800): spec **0.0472**, map **0.0847**, map skill **+0.2994**; phase sensitivity 0.069, flip ratio 0.85.
- Like-for-like comparison `L1_s0` (same start, same steps, 2,989 cases): 0.0495 / 0.0877 / +0.2495. Doubling the data gives −0.0023 in spectrum and −0.0030 in map.
- Less memorising: training map error at step 1000 is 0.084 with 5,970 cases and 0.075 with 2,989; at the end 0.078 and 0.072.
- Not measured: LLᵀ and the bridge heads on the same 5,970 cases (dropped for time). From the v8 scaling runs LLᵀ gains about as much from the same doubling (0.0849 at 3,000 → 0.0788 at 10,000), so this does not show the physics catching LLᵀ at equal data.

## FINAL (05:58– )

`final_models.json` written by `v9_post.py mkfinal` (S4_s0 left out: it is S3_s0). Physics: P_s0 (v6 BASE), W_s0, J_s0, S1, S2, S3, S5, S1c, L1, V9F_s1, V9F_s2, T6K, JS, JE, W_s1. Bridges: every head of 8 configurations (46 heads), their ensembles, and the two 16-head mixes. v5 LLᵀ re-scored with the same code (3 seeds + ensemble); v6 bridge from its v6 scoring. `src/v9_final.py` started 05:58, after two dry runs on val data (00:29, 03:43).

**06:21 FINAL done** (23.2 min, 74 entries, no failures; `final/results_final.json`, extra paired differences in `final/paired_extra.json`). Test spec / map and band spec / map:
v6 bridge 0.0563 / 0.0816, 0.0626 / 0.0816 · v5 LLᵀ single 0.0597 / 0.0815, 0.0692 / 0.0819 · v5 LLᵀ 3-network mean 0.0576 / 0.0789, 0.0664 / 0.0794 · P_s0 0.0596 / 0.0952, 0.0598 / 0.0885 · J 0.0595 / 0.0932, 0.0592 / 0.0863 · S1 0.0555 / 0.0880, 0.0559 / 0.0814 · S1c 0.0524 / 0.0850, 0.0548 / 0.0794 · S2 0.0522 / 0.0846, 0.0543 / 0.0791 · S3 0.0511 / 0.0840, 0.0548 / 0.0789 · S5 0.0511 / 0.0831, 0.0548 / 0.0788 · **L1 0.0498 / 0.0828, 0.0542 / 0.0791** · V9F_s1 0.0516 / 0.0833, 0.0543 / 0.0778 · V9F_s2 0.0526 / 0.0830, 0.0552 / 0.0781 · T6K 0.0499 / 0.0806, 0.0539 / 0.0770 · 8 heads on W 0.0542 / 0.0788, 0.0580 / 0.0784 · 8 heads on L1 0.0493 / 0.0788, 0.0551 / 0.0759 · **16 heads W + L1 0.0495 / 0.0769, 0.0543 / 0.0755** · 16 heads with index 0.0483 / 0.0757, 0.0538 / 0.0747.

**06:25 analysis written** (`metrics_v9.md`, `metrics_v9.json`, `chain.png`, `final_overview.png`); `SUMMARY_v9.md` written. Keep-awake released, queue runner stopped, no GPU jobs left. Closed before the 07:48 hard stop.
