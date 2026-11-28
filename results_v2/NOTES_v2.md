# v2 run notes (2026-11-09 21:41 → 2026-11-10 ~05:40)

Live notes, in chronological order. Results summary goes in `SUMMARY_v2.md` at the end.

## 21:41–21:55: Axis investigation and setup

**The wavelength axis is offset by +0.8 nm (true = labelled + 0.8 nm).** Three independent lines of evidence agree:

1. **Idler template, data only** (`src/axis_check.py`, 59,700 cases, val and test excluded). The seed-dependent part of the measured spectra correlates best with FWM idler positions (2ω_p − ω_s, pump fixed at 1556.8 nm) at δ = +0.80 nm. The correlation is 0.060 there, against 0.023 at δ = 0. A 30-sample bootstrap puts every maximum at +0.80 (0.05 nm grid). Plot: `axis_fix.png`.
2. **Filter edge versus the paper's stated window.** The paper says the DFT region of interest starts at 1557 nm. The measured spectra have a sharp short-wavelength edge whose half-maximum sits at a *labelled* 1556.17 nm, which implies δ ≈ +0.83 nm.
3. **The paper's setup figure (Fig. 4).** The DFT waveshaper passband starts at the red foot of the pump, so the pump should sit at the window's short-wavelength edge. With δ = 0 it would sit 6 pixels inside the window. With δ = +0.8 it sits at a labelled 1556.0 nm, right at the edge.

**Correction to v1.** v1's SUMMARY said the idler offset was "−0.85 nm" and that A's learned shift "went the other way (+0.53 nm)". That was a sign-convention error. In the model's convention both point the same way, and A had already moved most of the way (+0.53 of +0.8). v1's "override the shift" probe tested −0.2 to −1.0 nm, which is the wrong direction. SUMMARY.md and NOTES.md now carry a correction line.

**Orientation is fine.** The stored axis is descending (1565.96 → 1556.07 nm). The spectra are stored in the same order, which the pump region at the short-wavelength end confirms; there is no flip.

**The paper's figures match the data on the same labelled axis.** In Fig. 5a, the 2-seed spectra rise sharply at about 1556 nm and peak at about 1556.5–1557.3 nm. That matches the cached data, so the paper plots the same (uncorrected) labels.

**What changed in the model (v2):**
- **Fixed axis.** `det_shift` is frozen at +0.8 nm (`--det-shift 0.8 --fix-shift`). It is no longer a free parameter that can absorb other mismatches.
- **Waveshaper edge filter.** A sigmoid long-pass acts on the *optical* spectrum before the 0.48 nm blur, at a true wavelength initialised to 1557.0 nm with 0.05 nm width. Both values are learnable calibration parameters with a weak prior on the edge position (`--edge`). The pump at 1556.8 nm now sits just below this edge, as in the experiment.
- **Quick check.** Swapping the axis into the *old* A model barely changes val (spectrum 0.087 → 0.088), because the old A is nearly seed-independent. Any effect has to come from retraining.

**Protocol changes:**
- **Step budgets instead of wall-clock budgets.** Two physics jobs share the GPU, so wall time no longer determines how much a run trains.
- **Per-step gradient norms are logged** (total and per parameter group) in `<run>/gradnorms.npy`.
- **Test set locked.** `Dataset.torch_split("test")` raises unless `MI_TEST_UNLOCK=1`. Only `src/final_eval.py` sets it, once, after all training. No v2 training or analysis code reads test.
- **Outputs** go to `results_v2/`. The v1 code is backed up in `src_v1_backup/`.

**Run plan** (`src/run_v2.py`, priority order; budgets in optimiser steps):

| job | what | init | budget |
|---|---|---|---|
| A_fix | A re-fit under the fixed axis (map in loss from the start) | v1 A best | 2400 steps, B = 8 |
| B_s{0,1,2} | B, 3 training seeds | A_fix | 1200 steps, B = 8 |
| ABC_s{0,1,2} | A + B + C + DEL (λ = 0.1), 3 seeds | A_fix | 1800 steps, B = 4 |
| mlp_s{0,1,2} | paper-style MLP, 300 cases, 3 seeds | — | 4000 epochs |
| mlp_n3000_s{0,1,2} | MLP, 2,989 cases, 3 seeds | — | 1000 epochs |
| LC_n3000 | better of B / ABC (mean val over seeds), 2,989 cases | A_fix | 2× its 300-case steps |
| C{none,del,phase,l2}_s{0,1,2} | DEL experiment (below), 3 seeds × 4 conditions | v1 A best + fixed axis | 2500 steps, B = 4 |

**DEL experiment design.** The question is whether a variational penalty keeps an unrolled physics network trainable through chaotic dynamics. All four conditions use variant C (free per-layer filters and Kerr scale), the same base state and the same step budget:
- `none`: no penalty (v1 showed gradient norms of 1e3–1e8 and drift).
- `del`: in-band DEL penalty, λ = 0.1.
- `phase`: no penalty, but the free filters are restricted to all-pass (|H| = 1), so the network conserves energy by construction. This tests whether DEL's benefit is just "no spurious gain".
- `l2`: no DEL, but a generic function-space L2 penalty on the free filters (in-band mean |log H_free|² + Kerr-scale²). Its weight is 1.0, chosen so a typical 0.03 rad per-layer deviation costs about 1e-3, the size of the v1 DEL penalty. This tests whether any regulariser toward the physics prior would do.

**Outcome measures:**
- gradient-norm distribution (median, 99th percentile, fraction of steps above 1e3);
- val trajectory and best val;
- seed specificity (spread of predictions across cases);
- the free filters' net gain.

## 22:27–00:16: Laptop went into Modern Standby (lost 1 h 48 min)

- **What happened.** The system log has Kernel-Power 506 (entered standby) at 22:27:56 and 507 (resumed) at 00:16:12. The active power plan ("Turbo") sleeps after **5 min idle on AC**. The processes were suspended, not killed, and resumed where they stopped.
- **Fix.** `src/keepawake.py` holds a Windows power request (system and display required) until 06:15. Power settings are unchanged; the request disappears when the helper exits.
- **Replan.** Realistic shared-GPU time estimates replaced the earlier ones in `run_v2.py`. Priorities now are: required list first (A/B/ABC axis rerun with 3 seeds, then the learning curve), then DEL seed 1, then DEL seed 2. Seed-2 controls are the first thing cut. The orchestrator was restarted at 00:21 and adopted the three running jobs.
- **GPU now draws 75–90 W** (Turbo profile), against ~45 W in v1 (Silent). Two physics jobs share it at about 0.8–0.9 s/step each.

## 00:19: A_fix done (2400 steps, warm start from v1 A, axis fixed)

- **Val: spectrum 0.0858, map 0.1063, sum 0.1921.** v1 A was 0.0873 / 0.1062 (0.1935). The best state came at step 1400 of 2400.
- **The axis fix does not make A seed-specific.** The predicted case-to-case spectral spread is 0.009, against 0.014 for v1 A and 0.084 in the data. A stays in the noise-driven regime: γP0 = 50 /km, noise −36 dB, pump jitter at the 5% cap. Its limitation is the model class, as in v1. Any effect of the axis fix on seed-specific structure has to come through B / ABC.
- **The learned waveshaper edge is at a true 1557.07 nm, width 0.19 nm.** The edge position was free (weak prior) and landed on the paper's stated DFT window start of 1557 nm.
- **The full-band DEL monitor climbed from 0.07 to 1.1 during the corrections stage.** This is the out-of-band growth of the Ω²–Ω⁴ dispersion-correction basis already flagged in v1. The in-band dynamics are unaffected.

## 00:18: DEL experiment, first run: C with no penalty (Cnone_s0)

- **It never improved on its starting point.** The best val came at the first evaluation (step 250: 0.0864 / 0.1064), and val then drifted to 0.194–0.195.
- **Gradient norms exploded and stayed exploded.** Median over the run 5.8e7, 99th percentile 1.3e12, maximum 5.5e14. 89% of steps were above 1e3. Block medians rose 2.7e2 → 1.3e6 → 2.5e7 → 1.3e10 over 500-step blocks. Per-tensor clipping kept the updates finite, but the gradient direction is then dominated by chaotic sensitivity.
- **The free filters acquired net gain**: +4.5 dB at some frequencies and −4.9 dB at others, accumulated over 154 layers. The full-band DEL monitor rose from 0.25 to 2.2.
- **Reference (`lyapunov.json`, "base" = v1 A with the fixed axis):** a small in-band perturbation grows e^4.9 ≈ 136× over the fibre, and the fixed-parameter gradient norm has median 15 and max 42.

## 00:24–00:45: MLP seeds done; DEL experiment seed 0 (none / DEL / all-pass)

- **MLP, 300 cases, 3 seeds:** val spectrum 0.0798 ± 0.0010, map 0.0965 ± 0.0002. Seed 0 reproduces v1 exactly.
- **MLP, 2,989 cases, 3 seeds:** val spectrum 0.0601 ± 0.0003, map 0.0863 ± 0.0007.

**DEL experiment, seed 0** (2500 steps each; ‖g‖ is the pre-clip total gradient norm per step):

| run | best val sum (step) | median ‖g‖ | 99th pct ‖g‖ | steps > 1e3 | perturbation growth over the fibre (end state) | fixed-param ‖g‖ median (end) | net |H|² of free filters, detector window |
|---|---|---|---|---|---|---|---|
| base (v1 A + fixed axis) | — | — | — | — | e^4.9 | 15 | 0 dB |
| no penalty | 0.1928 (250) | 5.8e7 | 1.3e12 | 89% | e^10.2 (≈26,000×) | 5.3e9 | −5.1 … +5.7 dB |
| DEL λ = 0.1 | **0.1910** (2500) | 52 | 3.2e4 | 18% | e^8.4 | 1.0e3 | +1.5 … **+13.8 dB** |
| all-pass | 0.1912 (2000) | 7.8 | 38 | 0% | e^4.5 | 6.5 | 0 dB (by construction) |

**Mechanism.**
- **Unconstrained gain causes the blow-up.** The free per-layer filters acquire net gain or loss (|H| ≠ 1). Compounded over 154 layers and fed through the Kerr nonlinearity, that makes the unrolled network a much more chaotic map than the real fibre: a perturbation grows ~26,000× instead of ~136×. Its gradients explode with it, and training stalls at its first evaluation.
- **All-pass filters cure it completely.** Forbidding gain gives a network as tame as the physics (e^4.5), with no gradient above 200 in 2,500 steps.
- **DEL at λ = 0.1 delays it but does not stop it.** Gradients stayed at 11–15 for 1,250 steps. Then the filters built +13.8 dB of gain at 1563 nm, inside the detector window, and gradient norms rose to ~1e3 per block. The penalty term (~1e-2·λ) is small next to the data loss (~0.19), so the data fit can buy gain. v1's λ = 0.1 run under the old axis did not hit this within 6000 steps. With the axis fixed, the data apparently rewards in-band gain more.
- **Revised claim.** The thing that keeps an unrolled physics network trainable is *not creating spurious amplification*: energy conservation of the learned linear layers. The DEL penalty is a soft way to impose it, and its effect depends on its strength. A hard all-pass parameterisation imposes it exactly.
- **Accuracy at 300 cases.** DEL and all-pass tie on val (0.1910 vs 0.1912), and both beat no penalty (0.1928). Seed specificity is similar: predicted case-to-case spread 0.013 and 0.0125, against 0.009 with no penalty.
- **Added at 00:47: a DEL λ = 1 condition (3 seeds),** to test the dose-response: does a stronger variational penalty match the all-pass stability? Priority order is seed 1 of all conditions, then λ = 1 seeds 0 and 1, then seed 2 of none / DEL, then λ = 1 seed 2, then seed 2 of all-pass / L2.

## 01:02–02:02: L2 control, B seeds 0–2, ABC seed 0

**L2 control (Cl2_s0).**
- Best val sum 0.1918, at step 500.
- Median ‖g‖ 350; 33% of steps above 1e3; max 7e6.
- Perturbation growth e^8.4 (end state). Net filter gain held to ±3.7 dB.
- So a generic regulariser limits the gain magnitude but does not stop the blow-up: a few dB compounded over 154 layers is already enough. Stability ranking at seed 0: all-pass (0%) > DEL 0.1 (18%) > L2 (33%) > none (89%). Val ranking: DEL ≈ all-pass < L2 < none.

**B with the axis fixed, 3 seeds** (1200 steps from A_fix):

| seed | val spec | val map | sum | final train spec | median ‖g‖ | perturbation growth (end) |
|---|---|---|---|---|---|---|
| 0 | 0.0694 | 0.1012 | 0.1706 | 0.033 | 0.59 | e^6.0 |
| 1 | 0.0689 | 0.1008 | 0.1697 | 0.037 | 0.64 | e^6.1 |
| 2 | 0.0791 | 0.1033 | 0.1824 | 0.079 | 13 (max 4.8e4) | e^7.5 |

- **Seed 2 failed to train.** Its calibration drifted into a higher-gain, noisier regime (γP0 52 → 56 /km, input noise −37 → −34.5 dB). Seeds 0 and 1 went the other way (noise −39 to −40 dB, γP0 48–50).
- **The gradient blow-up started in the calibration and correction groups,** whose block medians rose from 0.4/1.8 to 7.9/150. The branch group followed.
- **This is the v1 "noise-dominated basin" failure,** now seen as a seed-dependent outcome: 2 of 3 seeds are good. It is the same chaos-driven trainability problem as in the DEL experiment, but reached through the physical calibration rather than the free layers.
- **Good seeds vs v1:** val 0.0692 / 0.1010, against v1 B's 0.0708 / 0.1007. That is a small spectrum gain from the axis fix and an equal map. Predicted case-to-case spread is 0.029–0.031.
- **Every B run was still improving at its last step** (best = 1200 of 1200).

**ABC seed 0** (A + branch + free filters + in-band DEL λ = 0.1, 1800 steps from A_fix):
- Val 0.0695 / 0.1020 (sum 0.1715), best at the last step.
- The most seed-specific model so far: predicted spread 0.035.
- **The least chaotic network of all:** perturbation growth e^3.0, below the physical base (e^4.9) and below B (e^6.0).
- Median ‖g‖ 4.8, max 160. The free filters reached +5.4 dB of net gain, but the DEL penalty kept the dynamics in check.

## 02:08–03:14: ABC seeds 1–2, learning-curve choice, DEL experiment seed 1

- **ABC, 3 seeds:** val sums 0.1715, 0.1711, 0.1721, i.e. **0.1716 ± 0.0005**. B's 3 seeds give 0.1742 ± 0.0071, with one failed seed. ABC is the more *reliable* model: same accuracy as B's good seeds, and no failures.
- **Learning curve.** By the pre-registered rule (lower mean val sum), the 2,989-case run uses ABC: 3600 steps, B = 4, DEL λ = 0.1, from A_fix. Started 02:38. At step 1800 its val is 0.0697 / 0.1026, with train ≈ val (no overfitting gap at this size).
- **No single quantity in the learned filters predicts which runs blow up.** Cnone_s1 reached +16.6 dB of net gain yet stayed fairly stable (median ‖g‖ 20). Cnone_s0 had only ±5 dB and blew up.
- **The network's own perturbation growth does track it.** Across 9 trained models, the order of e^(log-growth) matches the order of their gradient-norm statistics:
  - Cnone_s0: e^10.2
  - Cl2_s1: e^10.0
  - Cl2_s0: e^9.4
  - Cdel_s0: e^8.4
  - Cphase_s1: e^6.1
  - Cnone_s1: e^5.7
  - Cphase_s0: e^4.5
  - Cdel_s1: e^3.8
  - The physical base is e^4.9.
- **Interpretation.** Exploding gradients come from the *learned network itself* becoming more chaotic than the fibre (cf. known results on learning chaotic systems with RNNs). The constraints matter by how reliably they keep that sensitivity near physical.

**DEL experiment so far** (percentage = steps with ‖g‖ > 1e3; val = best val sum):

| condition | seed 0 | seed 1 |
|---|---|---|
| no penalty | 89%, 0.1928 | 0.6%, 0.1915 |
| L2 on filters | 33%, 0.1918 | 92%, 0.1932 |
| DEL λ = 0.1 | 18%, 0.1910 | 0%, **0.1869** |
| all-pass | 0%, 0.1912 | ~0%, 0.1914 |

- **Seed specificity** (predicted case-to-case spectral spread):
  - Cdel_s1: 0.018, the most seed-specific C model
  - Cdel_s0: 0.013
  - Cphase_s0 and Cphase_s1: 0.0125 and 0.005
  - no penalty and L2: ≤ 0.009
- **All-pass is reliably stable but not reliably useful.** One of its seeds is nearly seed-independent.
- **DEL gives the best C model and the most seed-specific one,** with one of two seeds partly unstable late in training.
- **L2 is not a substitute for DEL.** It is as unreliable as no penalty.

## 03:14–03:51: DEL λ = 1 (seed 0), L2 seed 1, learning curve done

- **L2 seed 1 blew up completely:** 92% of steps above 1e3, perturbation growth e^10.0, best val at step 750 (0.1932). Across two seeds, L2 is no safer than no penalty.
- **DEL λ = 1, seed 0:**
  - best val sum 0.1891, at the last step;
  - median ‖g‖ 4.8; 3.7% of steps above 1e3, all early, while the penalty was pulling the in-band residual from 0.014 to 0.0017;
  - end-state growth e^3.9, below physical;
  - free-filter gain held to +3.9 / −6.7 dB;
  - spread 0.016.
  - So stability scales with dose: λ = 1 is more stable than λ = 0.1 seed 0 (18%), and close to all-pass.
- **Chaos vs gradients** (`chaos_vs_gradients.png`):
  - Across the 8 finished C runs, the rank correlation between the trained network's perturbation growth and its median training ‖g‖ is **0.98**.
  - Across all 15 models it is 0.67, because B and ABC have structurally smaller gradients at a given growth.
  - Among the B seeds, the failed seed 2 is the most chaotic (e^7.5 vs e^6.0).
  - ABC is the least chaotic family (e^3.0–3.4).

**Learning curve (ABC, 2,989 cases, 1 seed, 3600 steps).**
- **Val: spectrum 0.0584, map 0.0987,** best at the last step. Train ≈ val throughout and val still falling, so a longer run would likely improve it.
- Median ‖g‖ 5.1. Predicted spread 0.034.

| training cases | ABC val spec / map | MLP val spec / map (3 seeds) |
|---|---|---|
| 300 | 0.0698 ± 0.0005 / 0.1017 ± 0.0002 (3 seeds) | 0.0799 ± 0.0010 / 0.0965 ± 0.0002 |
| 2,989 | 0.0584 / 0.0987 (1 seed) | 0.0601 ± 0.0003 / 0.0863 ± 0.0007 |
| 19,896 (v1, 1 seed) | — | 0.0491 / 0.0735 |

- **Spectrum: data efficiency of about 3× at 300 cases, about 1.3× at 2,989.** Interpolating the MLP log-linearly, ABC's 300-case spectrum error matches an MLP at ~1,000 cases. Its 2,989-case error matches an MLP at ~3,600–4,000 cases.
- **Maps: physics is worse at both sizes,** and the gap widens with data (0.005 at 300, 0.012 at 2,989).
- **The paper's target is not met by either model.** The paper reports 4.1% spectrum / 8.1% map with ~57k cases on a different val set. At ~5% of that data (2,989 cases) ABC gets 5.8% / 9.9% and the MLP 6.0% / 8.6%. "Paper accuracy with 5–10% of the data" is not shown.

## 03:52–04:55: last DEL runs, causal tests, final evaluation

- **DEL λ = 1:** seed 1 blew up (68% of steps above 1e3; growth e^10.2), with γP0 drifting 49 → 60 /km. Seed 2 was stable (0%, growth e^3.3, best C val 0.1885).
- **No penalty seed 2 blew up** (91%) *without* γP0 drift (49 → 46). The free layers alone can do it.
- **DEL λ = 0.1 seed 2 was stable** (0.2%, growth e^4.4). **All-pass seed 2 was stable** (0.8%, growth e^4.8).
- **Causal test 1 (no penalty seed 0, γP0 frozen):** 48% of steps above 1e3, against 89% with γP0 free; growth e^9.2 vs e^10.2. The γP0 drift amplifies the problem, but the free layers cause it too.
- **Causal test 2 (DEL λ = 1 seed 1, γP0 frozen):** **0%** of steps above 1e3, against 68%; growth e^4.6 vs e^10.2. With DEL holding the free layers, γP0 drift was the remaining route into chaos.
- **Final correlations:**
  - perturbation growth vs median training ‖g‖: Spearman 0.95 over the 16 C-type runs, 0.71 over all 24 models;
  - perturbation growth vs fixed-parameter ‖g‖: 0.74 over all 24 models;
  - end-of-training γP0 vs % of steps above 1e3: 0.51 over the C runs.
- **Final evaluation** (test, once): 04:51–04:55. Test agrees with val everywhere. See `SUMMARY_v2.md` §2–4 and `metrics_v2.md`.
- **Keep-awake helper** released at the end of the run.
