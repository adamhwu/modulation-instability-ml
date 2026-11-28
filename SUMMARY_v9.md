# v9 summary: bridge heads on W, the remaining physics-map items, consolidation

Run 2026-11-15 23:48 → 2026-11-16 06:24 (8 h budget, hard stop 07:48). Data protocol as in v5–v8: 2,989 non-band training cases, selection only on the 70 non-band val cases, test (200) and band set (1,000) scored once at the end.
Details: `results_v9/NOTES_v9.md` (live log), `results_v9/metrics_v9.md` (all tables), `ASSUMPTIONS.md` items 154–164.

**The brief arrived cut off** (it ends inside the METRICS list, both times it was pasted). The three goals, the data protocol, the carry-forward rule and the first two metric items are as written. The stage contents are my reconstruction from the next-step lists of the v7 and v8 summaries (ASSUMPTIONS 154). Check that list against what you meant.

## Result in short

All test and band numbers below are from the single final scoring (05:58–06:21); spectrum / map RMSE.

| model | test | band set |
|---|---|---|
| v6 bridge (the target of goal 1) | 0.0563 / 0.0816 | 0.0626 / 0.0816 |
| v5 LLᵀ, single network (3-seed mean) | 0.0597 / 0.0815 | 0.0692 / 0.0819 |
| **v9 bridge: 16 LLᵀ heads on W and on the new physics model** | **0.0495 / 0.0769** | **0.0543 / 0.0755** |
| **v9 physics model alone** (`L1_s0`, 2,989 cases) | **0.0498 / 0.0828** | **0.0542 / 0.0791** |
| v6 pooled physics (the starting point two runs ago) | 0.0596 / 0.0952 | 0.0598 / 0.0885 |

1. **Goal 1 is met.** The v9 bridge beats the v6 bridge on all four numbers, with intervals that exclude zero (test map −0.0047 [−0.0053, −0.0040], band map −0.0061 [−0.0064, −0.0058], spectra −0.0067 and −0.0083). Eight heads on W alone, the literal reading of the goal, also beat it on all four (0.0542 / 0.0788 and 0.0580 / 0.0784).
2. **Goal 2 produced the largest physics gain of the project.** With the v8 trace shift in the detector and the learned branch unfrozen, the physics model alone went from test 0.0595 / 0.0932 to 0.0498 / 0.0828. It now beats a single LLᵀ on test spectrum, band spectrum and band maps, and is 0.0012 behind on test maps. Two further seeds reproduce it.
3. **Your 10% question: yes.** The same continuation on 5,970 training cases instead of 2,989 gives test 0.0499 / 0.0806 and band 0.0539 / 0.0770: maps better by 0.0022 and 0.0021, spectra unchanged. LLᵀ on the same 5,970 cases was not run, so this does not show the physics catching LLᵀ at equal data.

Two things to keep in mind. In goal 1, most of the map gain on W comes from averaging heads, which helps a plain LLᵀ as well (3-head LLᵀ ensemble: 0.0576 / 0.0789 and 0.0664 / 0.0794); what the physics adds on top is shown in the table further down. In goal 2, most of the gain after the first stage is longer training of the branch, not the individual changes.

## Goal 1: beat the v6 bridge with LLᵀ heads on W

Same recipe as the v6 bridge (spectrum = physics spectrum + residual; map = normalise(diag(a)·R_phys·diag(a) + LLᵀ)), several heads on one physics network. Val, 70 cases:

| bridge | heads | val spec | val map | map skill | aligned spec / map |
|---|---|---|---|---|---|
| v6 recipe re-run on the v6 network (control), single head | 3 | 0.0566 | 0.0869 | +0.263 | |
| single head on W | 8 | 0.0558 | 0.0861 | +0.276 | |
| 8 heads on W, averaged | 8 | 0.0536 | 0.0824 | +0.338 | 0.0493 / 0.0823 |
| 8 heads on the final physics model (L1), averaged | 8 | 0.0493 | 0.0834 | +0.321 | 0.0444 / 0.0836 |
| **16 heads: W + L1** | 16 | **0.0491** | **0.0808** | +0.363 | 0.0447 / 0.0806 |
| 16 heads with the case index as a head input: W + L1 | 16 | 0.0480 | 0.0796 | +0.382 | 0.0442 / 0.0797 |

- A single head on W is the v6 bridge again. What beats it is **averaging heads** (a mean of valid maps is valid): each LLᵀ head overfits within about 750 steps, and their errors are largely independent.
- Heads on the new physics model are better one by one (0.0497 / 0.0841 against 0.0558 / 0.0861): the physics now improves the LLᵀ map in range, which it never did in v6. They are also more alike, so the mix of both sets is best.
- The index-aware variant is listed separately because the v6 bridge heads did not see the case index.

## Goal 2: everything not yet done for the physics maps

Chain from `J_s0` (v8: W + trace shift), trace shift on throughout, carry-forward rule from the brief, one seed, val at 1,024 shots.

| stage | change | val spec | val map | val map skill (gain) | kept |
|---|---|---|---|---|---|
| start | J_s0 | 0.0591 | 0.1005 | +0.015 | |
| S1 | learned branch unfrozen (0.3 × its old learning rate) + loss on the spectrum's slope | 0.0544 | 0.0946 | +0.128 (+0.113) | yes |
| S2 | the paper's inputs: sinc-shaped pump and seeds, input noise only on the seed side | 0.0508 | 0.0899 | +0.211 (+0.084) | yes |
| S3 | richer detector: learned 9-tap response and a uniform shift component | 0.0500 | 0.0888 | +0.232 (+0.020) | yes |
| S4 | training targets registered (each case's own offset removed) | 0.0500 | 0.0888 | +0.232 (0.000) | no |
| S5 | finer drift: 96-knot splines of the case index on pump power and detector gain | 0.0498 | 0.0879 | +0.246 (+0.014) | yes |

- **The step that mattered is S1.** v8 identified the trace shift as the missing measurement effect and found the frozen branch could not use it. Unfrozen, with the shift in place, the branch takes the map from 0.1005 to 0.0946 and the spectrum from 0.0591 to 0.0544 in 3,000 steps, and keeps going.
- **Most of S2's gain is training time, not the paper's inputs.** A control (`S1c_s0`: S1 continued for the same 4,000 steps, nothing else changed) reaches +0.200; S2 reaches +0.211. The sinc pulses and one-sided noise add about +0.011, within what one seed can do. S3 and S5 have no matched control and gained only in their last, low-learning-rate third, so their +0.020 and +0.014 are upper bounds for the changes themselves.
- **S4 failed.** Registering the training targets to the model's own prediction made them easier to fit (training spectrum error 0.050 → 0.033) and never helped on raw val data.
- **The seed-structure numbers v7 could not move are now at the data's level:** phase sensitivity 0.028 → 0.075 (data 0.072), idler-flip amplitude ratio 0.37 → 0.6–0.9, case-to-case variation 0.026 → 0.062 (fair target 0.075), pattern correlation with the measured maps 0.23 → 0.52 (single LLᵀ 0.53). This time they came with better maps.
- **Final physics model: `L1_s0`** = S5 continued for 4,000 more steps, chosen on val among S5, the control and L1. Val 0.0495 / 0.0877, map skill +0.250. 17,000 steps since J_s0. At the full learning rate the branch memorises (training map 0.072 against val 0.088); val gains arrive only when the rate decays.

## Goal 3: consolidation

- **Seeds of the final physics configuration** (all five kept options on at once from J_s0, 8,000 steps): val map skill +0.226 and +0.233 against +0.250 for the chain model (17,000 steps). Test 0.0516 / 0.0833 and 0.0526 / 0.0830; band 0.0543 / 0.0778 and 0.0552 / 0.0781. The result does not depend on the seed or on the stage-by-stage path.
- **Models that had val results only** are now scored: J (v8, W + trace shift) test 0.0595 / 0.0932, band 0.0592 / 0.0863; JS 0.0591 / 0.0933, 0.0589 / 0.0865; JE 0.0659 / 0.0949, 0.0644 / 0.0877; W seed 1 0.0604 / 0.0945, 0.0603 / 0.0877 (W seed 0: 0.0593 / 0.0944, 0.0584 / 0.0874). The v8 trace shift alone was worth 0.0012 in test maps and 0.0011 in band maps over W.
- **Optional 10% data** (`T6K_s0`): see the short result and the table below.

## FINAL: test (200) and band set (1,000), scored once

Scored 05:58–06:21 by `src/v9_final.py`, after two dry runs on val data; 74 entries, no failures. Physics models: 1,024 shots, noise seed 2025, best-on-val states. Brackets: bootstrap 95% interval. "Aligned" = offset-aligned RMSE.

| model | test spec raw / aligned | test map raw [95% CI] / aligned | band spec raw / aligned | band map raw [95% CI] / aligned |
|---|---|---|---|---|
| v6 bridge (v6 scoring, 3-seed mean) | 0.0563 / – | 0.0816 [0.0788, 0.0843] / – | 0.0626 / – | 0.0816 [0.0805, 0.0827] / – |
| v5 LLᵀ single (3-seed mean) | 0.0597 / 0.0518 | 0.0815 / 0.0816 | 0.0692 / 0.0602 | 0.0819 / 0.0832 |
| v5 LLᵀ, 3 networks averaged | 0.0576 / 0.0498 | 0.0789 [0.0761, 0.0816] / 0.0788 | 0.0664 / 0.0577 | 0.0794 [0.0783, 0.0805] / 0.0804 |
| v6 pooled physics (P_s0) | 0.0596 / 0.0532 | 0.0952 [0.0923, 0.0979] / 0.0958 | 0.0598 / 0.0526 | 0.0885 [0.0873, 0.0896] / 0.0892 |
| J (v8: + trace shift) | 0.0595 / 0.0531 | 0.0932 [0.0903, 0.0959] / 0.0940 | 0.0592 / 0.0519 | 0.0863 [0.0851, 0.0873] / 0.0871 |
| S1 (+ branch unfrozen) | 0.0555 / 0.0491 | 0.0880 [0.0852, 0.0905] / 0.0890 | 0.0559 / 0.0488 | 0.0814 [0.0804, 0.0823] / 0.0827 |
| control: S1 + 4,000 steps | 0.0524 / 0.0472 | 0.0850 [0.0824, 0.0876] / 0.0858 | 0.0548 / 0.0485 | 0.0794 [0.0784, 0.0803] / 0.0808 |
| S5 (end of the chain) | 0.0511 / 0.0452 | 0.0831 [0.0807, 0.0857] / 0.0840 | 0.0548 / 0.0470 | 0.0788 [0.0779, 0.0798] / 0.0803 |
| **L1 (final physics model)** | **0.0498** / 0.0447 | **0.0828** [0.0802, 0.0854] / 0.0835 | **0.0542** / 0.0474 | **0.0791** [0.0781, 0.0801] / 0.0807 |
| final configuration, seed 1 | 0.0516 / 0.0454 | 0.0833 [0.0807, 0.0859] / 0.0843 | 0.0543 / 0.0474 | 0.0778 [0.0768, 0.0788] / 0.0792 |
| final configuration, seed 2 | 0.0526 / 0.0466 | 0.0830 [0.0805, 0.0856] / 0.0841 | 0.0552 / 0.0482 | 0.0781 [0.0772, 0.0791] / 0.0798 |
| physics on 5,970 cases (T6K, optional) | 0.0499 / 0.0446 | 0.0806 [0.0781, 0.0830] / 0.0811 | 0.0539 / 0.0473 | 0.0770 [0.0760, 0.0780] / 0.0784 |
| bridge: 8 heads on W | 0.0542 / 0.0476 | 0.0788 [0.0761, 0.0814] / 0.0794 | 0.0580 / 0.0512 | 0.0784 [0.0773, 0.0794] / 0.0800 |
| bridge: 8 heads on L1 | 0.0493 / 0.0438 | 0.0788 [0.0762, 0.0814] / 0.0794 | 0.0551 / 0.0483 | 0.0759 [0.0749, 0.0769] / 0.0777 |
| **bridge: 16 heads, W + L1** | **0.0495** / 0.0438 | **0.0769** [0.0743, 0.0796] / 0.0773 | **0.0543** / 0.0478 | **0.0755** [0.0744, 0.0765] / 0.0769 |
| bridge: 16 heads with index input, W + L1 | 0.0483 / 0.0430 | 0.0757 [0.0731, 0.0781] / 0.0764 | 0.0538 / 0.0476 | 0.0747 [0.0737, 0.0757] / 0.0763 |

Every map of every model is a valid correlation matrix. Map skill and VRMSE for all 74 entries are in `results_v9/metrics_v9.md`. Single heads (mean of 8): on W 0.0565 / 0.0823 and 0.0608 / 0.0817; on L1 0.0499 / 0.0798 and 0.0560 / 0.0777.

Paired differences (raw RMSE, 95% interval over cases; negative = better):

| comparison | test spec | test map | band spec | band map |
|---|---|---|---|---|
| 16-head bridge − v6 bridge | −0.0067 [−0.0081, −0.0055] | −0.0047 [−0.0053, −0.0040] | −0.0083 [−0.0090, −0.0077] | −0.0061 [−0.0064, −0.0058] |
| 8 heads on W − v6 bridge | −0.0021 [−0.0031, −0.0011] | −0.0028 [−0.0033, −0.0023] | −0.0046 [−0.0052, −0.0040] | −0.0032 [−0.0034, −0.0030] |
| 16-head bridge − 3-network LLᵀ | −0.0080 [−0.0099, −0.0059] | −0.0020 [−0.0027, −0.0012] | −0.0121 [−0.0132, −0.0111] | −0.0039 [−0.0043, −0.0036] |
| 8 heads on W − 3-network LLᵀ | −0.0034 [−0.0051, −0.0015] | −0.0001 [−0.0006, +0.0004] | −0.0083 [−0.0094, −0.0073] | −0.0010 [−0.0013, −0.0007] |
| physics L1 − single LLᵀ | −0.0098 [−0.0124, −0.0071] | +0.0012 [+0.0000, +0.0026] | −0.0150 [−0.0163, −0.0138] | −0.0028 [−0.0035, −0.0022] |
| physics L1 − v6 bridge | −0.0064 [−0.0085, −0.0044] | +0.0011 [−0.0001, +0.0024] | −0.0084 [−0.0095, −0.0074] | −0.0025 [−0.0031, −0.0020] |
| physics L1 − J (v8) | −0.0096 [−0.0119, −0.0075] | −0.0105 [−0.0119, −0.0090] | −0.0051 [−0.0060, −0.0041] | −0.0072 [−0.0078, −0.0067] |
| physics on 5,970 cases − L1 | +0.0001 [−0.0012, +0.0016] | −0.0022 [−0.0028, −0.0015] | −0.0002 [−0.0007, +0.0004] | −0.0021 [−0.0023, −0.0018] |
| S2 (paper inputs) − control at equal steps | −0.0002 [−0.0009, +0.0006] | −0.0004 [−0.0008, −0.0001] | −0.0005 [−0.0008, −0.0001] | −0.0003 [−0.0005, −0.0002] |

Reading the table:
- **Bridge.** On W the heads tie a 3-network LLᵀ on test maps (−0.0001) and are slightly ahead on band maps; the map gain over the v6 bridge there is the averaging. With the new physics model added the bridge is ahead of the LLᵀ ensemble on maps too (−0.0020 test, −0.0039 band), and far ahead on spectra. That part is the physics.
- **Physics alone** is now a competitive map model: within 0.0012 of a single LLᵀ in range and 0.0028 better out of range, with spectra better by 0.010 and 0.015. Against a 3-network LLᵀ it is 0.0038 behind on test maps and level on band maps.
- **Offset alignment** removes 0.005–0.008 from every model's spectrum error (physics L1 0.0498 → 0.0447, LLᵀ ensemble 0.0576 → 0.0498) and nothing from the maps, where the interpolation it needs costs slightly more than the shift gains. The ranking of models is the same raw and aligned.
- **The paper's input shapes** are worth 0.0004 in test maps at equal training length: real but negligible.

## What worked

- **Unfreezing the learned branch once the measurement model was right** (S1). Everything v7 tried with the branch frozen moved the map skill by about 0.01; this moved it by 0.11 in one stage and 0.23 over the chain, with the spectrum improving as well. Phase sensitivity, flip amplitude and pattern correlation reached the data's level as a by-product.
- **Averaging LLᵀ heads.** Each head overfits within a few hundred steps; a mean of 8 is 0.003–0.004 better in maps and stays a valid map.
- **Heads on the new physics model.** One head there is as good as eight on W in maps and much better in spectrum, so the physics now carries map information the head can use.
- **More training cases for the physics** (optional run): less memorising, 0.002 better maps on both sets.
- **The control run.** Without it the paper inputs would have been credited with a gain that belongs to training time.

## What did not

- **Registered training targets** (S4): easier to fit, no transfer to raw data. Not kept.
- **The paper's pulse shapes and one-sided noise** (S2): kept by the rule, but worth about a tenth of what the rule credited to them.
- **Richer detector and finer drift** (S3, S5): kept by the rule; their gains (+0.020, +0.014 val map skill) arrived only in the low-learning-rate tail of each stage and have no matched control. Treat them as unproven.
- **Training the branch at its full learning rate.** Past about 10,000 steps it memorises: training map error 0.072, val 0.088.
- **A first batch of heads "on J"** read the wrong cache file (a v6 run of the same name) and was discarded; nothing from it is reported.

## Dropped, and why

- **SPARE, not run:** the v6 open item (under-trained LLᵀ comparison).
- **OPTIONAL, not run:** LLᵀ / bridge heads trained on the same 5,970 cases. The physics half of the 10% variant was run.
- **Not run:** `llt`-type heads on W and L1 (equal to `sum` heads on the v6 network), matched controls for S3 and S5, more than one seed per chain stage.
- Seeds were not reduced: the final physics configuration has three runs (the chain model and two seeds).

## Next steps

1. **Regularise the branch instead of freezing it.** It is where the gain is and it memorises. Lower learning rate from the start, weight decay, or shared weights across layers, with the 8,000-step one-go recipe of the seed runs as the base.
2. **Run LLᵀ and the bridge on the 5,970 cases** to finish the 10% comparison, then decide whether the protocol should move to 10%.
3. **Put heads on several physics seeds** (L1 and the two seed runs). The heads on one physics model are too alike; mixing W and L1 already gave 0.002–0.003.
4. **Matched controls for the detector response and the finer drift**, or drop them: the model without them (the control at equal steps) is the simpler one.
5. **Physics ensemble.** Three physics runs exist; averaging their shots or their maps is untested and is the physics counterpart of what helped LLᵀ.
6. From v8, still open: whether the trace shift is sampling jitter or a real frequency shift, and the diagnostic mode with the measured spectrum as an input.

## Files

- `results_v9/`: `NOTES_v9.md`, `metrics_v9.md`, `metrics_v9.json`, `final/results_final.json`, `chain.json`, `final_base.json`, `bridge_val.json`, `bridge/` (heads), figures `chain.png`, `final_overview.png`.
- Physics runs of v9 are stored with the v7/v8 ones under `results_v7/runs/` and `results_v7/checkpoints/` (`S1_s0` … `S5_s0`, `S1c_s0`, `L1_s0`, `V9F_s1`, `V9F_s2`, `T6K_s0`).
- Code: `src/v9_common.py` (offset-aligned metric, caches), `v9_bridge.py`, `v9_bridge_table.py`, `v9_chain.py`, `v9_post.py`, `v9_final.py`, `v9_analyze.py`, `v9_runner.py`; the new physics options are in `src/v7_common.py` and `src/train_v7.py` (arm `V9`).
