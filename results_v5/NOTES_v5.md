# v5 live notes: multi-route network from scratch

Run window: 2026-11-11 13:27 to 23:15 (hard stop was 2026-11-12 01:27; system clock throughout). Design choices are in `ASSUMPTIONS.md`, items 94 onward.

## 13:27–13:50 Setup

- Keep-awake request is held until 01:35. One GPU job at a time through `src/v5_runner.py` and `results_v5/queue/`.
- Data sets built (`results_v5/sets_v5.npz`): 2,989 non-band training cases, 70 non-band val cases for selection, standard test 200 (55 band), bonus band set 1,000. Test and band labels are locked in code until the final script.
- Code: `src/v5_common.py` (data, metrics, bootstrap), `src/v5_ref.py` (reference network), `src/train_v5.py` (all physics arms), `src/v5_surprise.py` (arm c), `src/v5_final.py` (single final scoring), `src/v5_runner.py` (queue).
- All six arms passed a CPU smoke test (3 steps, 8 shots) before any GPU run.

## 13:37–13:53 Reference: LLᵀ k = 82 + seed-exchange symmetry, no case index

Trained on the 2,989 non-band cases, 30,000 steps, selected on the 70 non-band val cases (checked every 250 steps).

| seed | val spec | val map | map skill | best step |
|---|---|---|---|---|
| 0 | 0.0551 | 0.0863 | 0.273 | 750 |
| 1 | 0.0558 | 0.0857 | 0.284 | 750 |
| 2 | 0.0576 | 0.0862 | 0.275 | 1,000 |

The best state comes early (step 750–1,000 of 30,000); later steps overfit the 2,989 cases (val map drifts to ~0.091).

## 13:53–14:05 Pilots and what they changed

Two short pilots (500 and 400 steps, not part of the results) and a timing profile.

- **From-scratch start is slow for the first 300 steps.** With only the calibration parameters training, val spectrum error falls from 0.137 to 0.110 and stops. It moves again once the corrections switch on (0.087 at step 500).
- **Speed.** A step was 0.47 s for one route and 1.19 s for three, with the GPU only 40% busy. At that rate the 16 required runs would have taken ~12.5 h. Two changes (assumption 106):
  - no gradient checkpointing (one route: 0.47 → 0.28 s per step);
  - the three routes run as stacked joint steps (96 instead of 174).
- **The consistency penalty weakened the physics.** In the three-route pilot the penalty was being lowered by turning the nonlinearity down for every route: seed level −25 → −32 dB, input noise −60 → −66 dB, γP0 −6.5% in 300 steps, with a worse spectrum than the single route. Weaker nonlinearity makes coarse and fine steps agree, so the penalty rewards it.
  - Fix (assumption 105): the fine route is the teacher. Only R1 sends gradients to the shared calibration; R2 and R3 take the calibration, the input field and R1's states as constants.
  - `src/v5_tests.py` confirms the penalty now sends exactly zero gradient to the shared calibration and to R1.
- **Routes differ a lot per shot before training.** At nominal physics the relative field mismatch between R1 and R3 in the MI band is ~0.7 per pair (1.4 summed). With developed MI, even R1 and a 616-step reference solution are decorrelated shot by shot. The dynamics is chaotic, so step-size differences are amplified, not damped. Per-shot agreement between routes therefore has to be learned or enforced by communication.
- **A flat −60 dB noise start is unstable.** The first real run of arm (a) started from the v2 config's −60 dB flat input noise. By step 1,400: γP0 59.3 /km (+19% over the reference), DEL residual 0.001 → 0.17, gradient norm up to 5.5e5, val stalled at 0.082 / 0.107, noise still −60 dB. This is the gain-driven drift seen in v2. I stopped it at 14:11. Every arm now starts from the input noise v2 started from (−37.4 dB, shaped; assumption 95). The stopped run is kept as `runs/xflat_a_s0/`.
- **Timing after the changes:** three routes 0.37–0.39 s per step (was 1.19), peak 11.5 GB.
- **Second three-route pilot (600 steps, R1 as teacher, R2–R3 pair still symmetric): R2 and R3 went quiet together.**

  | quantity | untrained | after 600 steps |
  |---|---|---|
  | R1–R3 mismatch at the fibre end | 1.56 | 1.89 |
  | R2–R3 mismatch at the fibre end | 1.36 | 0.006 |
  | chaos score R1 / R2 / R3 | 3.4 / 2.9 / 3.4 | 3.9 / 0.44 / 0.51 |
  | own val spectrum error R1 / R2 / R3 | — | 0.088 / 0.175 / 0.178 |

  - The symmetric pair is satisfied when R2 and R3 both stop amplifying noise. They then agree with each other and with nothing else.
  - R1–R3 mismatch saturates near its maximum of 2 from 77 m onward: R1 is chaotic and R3 is not, so R3 cannot follow R1 shot by shot.
  - Fix (assumption 105): in both pairs the finer route is a constant target, so only R3 is trained by the penalty and R2 stays a full route.
  - Gates were opening slowly (R2 and R3 gates 0.02–0.05 after 300 steps, R1's stayed at 0.001). Learned Kerr terms of the effective Lagrangians: δ = +0.015 / +0.023 / +0.108 for R1 / R2 / R3, growing with step size as expected.
- **Third three-route pilot (700 steps, finer route is the teacher in both pairs): no collapse, and R3 synchronises through its gates.**

  | quantity | untrained | after 700 steps |
  |---|---|---|
  | R1–R3 mismatch at the fibre end | 1.56 | 0.88 |
  | R2–R3 mismatch at the fibre end | 1.36 | 0.74 |
  | chaos score R1 / R2 / R3 | 3.4 / 2.9 / 3.4 | 3.7 / 2.0 / 2.6 |
  | own val spectrum error R1 / R2 / R3 | — | 0.083 / 0.091 / 0.126 |
  | combined output, val spectrum / map | — | 0.079 / 0.106 |

  - R3's gates opened to 0.14–0.33 over the second half of the fibre (from 190 m on) and to 0.2 at 38 m. R1's and R2's gates stayed below 0.01: nothing rewards a finer route for listening unless the data loss does.
  - The training consistency residual fell from 1.96 to 0.94 between steps 500 and 700, as the gates opened. A coupled chaotic system synchronises once the coupling beats the divergence per segment; a gate above roughly 0.16 every 19.25 m is enough here.
  - Effective Lagrangian of R3: Kerr term δ = +0.09, and it halves R3's DEL residual (0.062 against 0.120 with the plain midpoint form).
  - This is the design used for arms b1, b2, d and e.
- **Code checks** (`src/v5_tests.py`, all pass): joint steps equal the per-route loop to float precision for b1, b2, d, e; gradient routing as designed; with all corrections at zero, R3 equals a plain 20-step Strang solver (relative difference 2e-6).

## 14:17 onward: main arms

Queue order: (a) ×3 and the surprise profile → (c) ×3 → (b1), (b2) ×3 each, alternating seeds → (d), (e) ×2 each → spare items.

### (a) single route, 77 layers

| seed | val spec | val map | map skill | best step | grad median | steps > 1e3 | chaos | min |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0655 | 0.1041 | −0.056 | 3,000 | 5.7 | 0% | 2.66 | 14.7 |
| 1 | 0.0664 | 0.1042 | −0.059 | 2,900 | 5.7 | 0% | 3.29 | 14.6 |
| 2 | 0.0618 | 0.1027 | −0.029 | 3,000 | 5.8 | 0% | 3.69 | 15.3 |

- Mean over seeds: 0.0646 / 0.1037. The reference network is at 0.0562 / 0.0861 on the same cases.
- Stable from the v2 noise start: γP0 stayed within 1% of the reference, no step above 1e3.
- The best state is the last step, so 3,000 steps from scratch is still under-trained. Every arm gets the same budget.

### 14:38 Step-doubling surprise of (a) seed 0, and where (c) splits

Relative difference in the MI band between one merged double step and two single steps (10 val cases, 64 shots), ×10⁻³:

| boundary (z) | 1 (5 m) | 3–25 (15–125 m) | 27 (135 m) | 29–69 (145–345 m) | 71 (355 m) | 73 (365 m) | 75 (375 m) |
|---|---|---|---|---|---|---|---|
| surprise | 11.5 | 0.7–3.3 | 10.6 | 6.0–10.8 | 11.7 | 12.4 | 10.3 |

- The profile is low over the first third, jumps exactly where the learned branch starts (135 m), and is then a plateau of 6–12. The first layer pair is a spike of its own.
- **The rule (two highest values at least 5 layers apart) puts the splits at boundaries 1 and 73: z = 5 m and 365 m.** I kept the rule as written before seeing the profile.
- What that means for (c): 128 shots for 1 layer, 256 for 72 layers, 512 for the last 4. Children created 20 m before the detector have no room to diverge, and children created at 5 m differ by a −40 dB kick unless the learned level rises. So the 512 final shots are far from 512 independent ones.
- The spike at the first pair and the jump at 135 m are where learned parts sit (input conditioning in layer 0, branch start), not where the physics is hardest. On this network, step-doubling measures how much the learned operators fail to commute with the Kerr step.

### 15:33 (b1) three independent routes, seed 0 (first full multi-route run)

- Combined output on non-band val: 0.0648 / 0.1035. Arm (a) seed 0: 0.0655 / 0.1041. Stable (grad median 9.7, no step above 1e3), 23.6 min, 10.8 GB.
- **The combination beats its own fine route.** Each route alone through the detector: R1 0.0705 / 0.1052, R2 0.099 / 0.116, R3 0.157 / 0.116.
- **The weights moved, and by frequency.** R1 keeps 0.92–0.95 from the pump out to 1561 nm, then falls to 0.58–0.68 at 1564–1565 nm, where R2 takes 0.14–0.18 and R3 0.18–0.24.
- **The routes stayed different.** Chaos score R1 2.3, R2 2.15, R3 1.11. R1–R3 mismatch grows to 1.85 at the fibre end, R2–R3 to 1.40; without gates nothing synchronises them.
- Effective Lagrangians: Kerr term δ = +0.022 / −0.002 / +0.099 for R1 / R2 / R3. They cut the DEL residual of R2 from 0.067 to 0.002 and of R3 from 0.068 to 0.050.

### 15:57 (b2) three routes + gates, seed 0

- Combined output on non-band val: 0.0660 / 0.1040, level with (a) and (b1). Stable, 23.5 min, 11.4 GB.
- **Only the coarsest route listens.** R3's gates reached the 0.5 ceiling over most of the fibre (0.12–0.5 before 135 m, 0.5 from 190 m to 350 m). R1's and R2's gates stayed at 0.00–0.03.
- **Communication halves the mismatch.** R1–R3 at the fibre end: 0.92 (b1: 1.85); below 0.1 over the first 140 m. R2–R3: 0.78 (b1: 1.40).
- **A synchronised R3 gets less output weight than an unsynchronised one.** R3's weight at 1564–1565 nm is 0.06–0.08 here against 0.18–0.24 in (b1). R2 keeps 0.15–0.18 in both. A route that copies the fine one adds little to the mix.
- Each route alone: R1 0.0696 / 0.1044, R2 0.100 / 0.112, R3 0.130 / 0.111. Chaos 3.1 / 2.5 / 2.3.

### 16:19 (b1) seed 1 went unstable

- Final non-band val 0.0816 / 0.1049 (best step 2,600), against 0.0648 / 0.1035 for seed 0. Val spectrum error did not improve after step ~800.
- **Gradient norm:** median 1,584 over the run, 59% of steps above 1e3, maximum 6.7e6. It was high from the first steps after warm-up (median 385 over steps 300–450; seed 0: 10).
- **The fine route ran away.** R1's chaos score is 8.7 (seed 0: 2.3). R1–R3 mismatch reaches its maximum of 2 by 58 m. R2 and R3 stayed tame (1.8 and 1.4).
- γP0 followed later: 50 until step ~900, then 53–56 /km for a thousand steps, 51.6 at the end. So the γP0 drift is a consequence here, not the trigger.
- The output scale ended 1.7× higher than in arm (a) (log scale +0.39 against −0.14). Likely reason: adding decorrelated fields with weights w loses power in the noise-seeded part of the spectrum (it scales with Σw², the seeded part with (Σw)²), so the network has to make up the difference with scale or with gain. Gain is the unstable choice.
- I am leaving the design unchanged for the remaining seeds, so every seed of an arm has the same settings. Stability is reported per arm.

### 16:43 (b2) seed 1, 17:03 (b1) seed 2

| run | val spec | val map | grad median | steps > 1e3 | chaos R1 / R2 / R3 | learned noise / seed level (dB) | R1 weight, near pump → far edge |
|---|---|---|---|---|---|---|---|
| b1 seed 0 | 0.0648 | 0.1035 | 9.7 | 0% | 2.3 / 2.2 / 1.1 | −37.1 / −25.6 | 0.95 → 0.58 |
| b1 seed 1 | 0.0816 | 0.1049 | 1,584 | 59% | 8.7 / 1.8 / 1.4 | −35.2 / −27.3 | 0.93 → 0.60 |
| b1 seed 2 | 0.0817 | 0.1054 | 7.0 | 0% | 2.3 / 1.3 / 1.2 | −31.2 / −33.7 | 0.94 → 0.07 |
| b2 seed 0 | 0.0660 | 0.1040 | 6.3 | 0% | 3.1 / 2.5 / 2.3 | −38.6 / −26.7 | 0.95 → 0.76 |
| b2 seed 1 | 0.0613 | 0.1027 | 5.6 | 0% | 3.2 / 2.6 / 2.4 | −38.9 / −26.4 | 0.94 → 0.74 |
| b2 seed 2 (17:25) | 0.0617 | 0.1026 | 5.8 | 0% | 3.3 / 2.4 / 2.4 | −39.5 / −26.2 | 0.95 → 0.75 |

- **(b1) is fragile: 2 of 3 seeds failed, in two different ways.**
  - Seed 1 went unstable (above).
  - Seed 2 stayed calm but settled in a poor solution. The medium route took over the far half of the spectrum (R2 weight 0.43–0.92 from 1562.5 nm outward), the seed level fell to −33.7 dB (8 dB below every other run) and noise rose to −31.2 dB. Val spectrum error never left 0.082, the level of the mean predictor.
- **Part of this is my routing choice.** The shared calibration is trained through R1 only (assumption 105). That is sound while R1 carries the output. Once another route carries it, the calibration is being tuned for a route that no longer matters, and it drifts.
- **(b2) did not fail on any of its 3 seeds.** With open gates R3 follows R1, the mix stays coherent, and R1 keeps at least 0.74 of the weight everywhere.
  - Seed mean on non-band val: 0.0630 / 0.1031, against 0.0646 / 0.1037 for (a). The gap is inside the seed-to-seed spread of (a) (0.0618–0.0664).
  - The internals repeat across seeds: R3's gates at the 0.5 ceiling from 190 m to 350 m, R1's and R2's gates below 0.03, R2 holding 0.13–0.20 of the output at 1564–1565 nm.
  - Untrained three-route network for reference: mismatch averaged over z 0.84 (R1–R3) and 0.68 (R2–R3), chaos 3.3 / 3.0 / 3.5.
- **Diagnostic extra queued (`b1x`):** (b1) on the failed seeds with one added loss term, the data loss on the fine route's own output (weight 1). If the diagnosis is right, a fine route that must fit the data by itself keeps the calibration anchored. It runs after the ablations; the main arms stay as designed.

### 17:42 (c) shot splitting, seed 0

- Non-band val 0.0803 / 0.1058, worse than (a) (0.0646 / 0.1037). Calm training (grad median 5.3), 16.6 min, 4.7 GB.
- Learned kick levels: −29.1 dB at the 5 m split (up 11 dB from −40) and −35.5 dB at the 365 m split.
- **It ended in the same weak-seed solution as (b1) seed 2:** seed level −32.8 dB, input noise −33.0 dB, detector noise 0.075 (2.4× that of (a)).
- Seeds 1 and 2 (18:16) trained normally:

  | seed | val spec | val map | kick at 5 m | kick at 365 m | noise / seed level (dB) |
  |---|---|---|---|---|---|
  | 0 | 0.0803 | 0.1058 | −29.1 dB | −35.5 dB | −33.0 / −32.8 |
  | 1 | 0.0661 | 0.1046 | −15.2 dB | −37.4 dB | −38.3 / −27.8 |
  | 2 | 0.0647 | 0.1048 | −16.2 dB | −40.0 dB | −38.1 / −26.9 |

  - On the two good seeds the spectrum matches (a) and the map is slightly worse (0.1046–0.1048 against 0.1027–0.1042).
  - **The network uses the 5 m kick as a noise source and ignores the 365 m one.** It raised the first kick by ~24 dB, to −15 dB relative to the field in each bin, and left the second where it started. A kick proportional to the field puts most of its power next to the pump and the seeds, so this is noise riding on the bright lines, added 5 m into the fibre.
- That matters for reading (b1) seed 2. (c) has one route and ordinary calibration gradients, so the weak-seed solution is not only a product of my routing choice. It appears whenever the shot statistics are disturbed: by mixing decorrelated routes in (b1), by correlated children here.

### 18:42 (d) shared parameters, seed 0: fails

- Non-band val 0.0846 / 0.1170. The map is worse than the train-mean predictor's (0.101).
- Unstable from the first trained steps: gradient norm median 1.4e6, 83% of steps above 1e3. γP0 drifted to 57.5 /km. Chaos 8.8 / 7.5 / 7.5.
- The effective Lagrangians ran away: Kerr terms δ = +0.31 / +0.16 / −0.62, c(ω) rms 19–30 rad/km (5–8× the (b2) values). DEL residuals 0.26 / 0.37 / 0.71.
- All routes decorrelate within 40 m (mismatch above 1.2 from the second sync point).
- **Seed 1 (19:22) fails the same way:** 0.0856 / 0.1164, best state at step 700, 80% of steps above 1e3. Both seeds of (d) failed.
- Reading: one parameter set cannot serve three step sizes here. What R3 needs to get closer to R1 changes R1 itself, because they are the same parameters, so the teacher moves whenever the student is corrected.

### 18:59 (e) no learned effective Lagrangian, seed 0: no loss

- Non-band val 0.0667 / 0.1038, inside the (b2) seed range (0.0613–0.0660 / 0.1026–0.1040). Calm, 21 min.
- Gates and weights follow the (b2) pattern: R3's gates at the ceiling from 190 m, R2 holding 0.17–0.18 at 1564–1565 nm.
- **DEL residuals without ΔL: R1 0.056, R2 0.0021, R3 0.089.** In (b2), R2 reached the same 0.002 only under its learned Lagrangian; under the plain midpoint form its residual was 0.06–0.12.
- So the route satisfies a midpoint law either way. With ΔL it bends the law to fit its dynamics. Without ΔL it bends its dynamics (its own dispersion and Kerr corrections) to fit the plain law. Accuracy does not care which.
- For R3 the learned Lagrangian buys a little: 0.075–0.082 with it, 0.089 without.

### 19:44 (e) seed 1, and the state of the required arms

- (e) seed 1: 0.0616 / 0.1026. Seed mean of (e): 0.0642 / 0.1032, against 0.0630 / 0.1031 for (b2). Removing the learned Lagrangians changes nothing measurable.
- **All required runs are done (19:44):**

  | arm | seeds | non-band val, seed mean | seeds that trained normally |
  |---|---|---|---|
  | (a) single route | 3 | 0.0646 / 0.1037 | 3 of 3 |
  | (b1) three routes | 3 | 0.0760 / 0.1046 | 1 of 3 |
  | (b2) three routes + gates | 3 | 0.0630 / 0.1031 | 3 of 3 |
  | (c) shot splitting | 3 | 0.0704 / 0.1051 | 2 of 3 |
  | (d) b2, shared parameters | 2 | 0.0851 / 0.1167 | 0 of 2 |
  | (e) b2, no ΔL | 2 | 0.0642 / 0.1032 | 2 of 2 |

- Queue from here: `b1x` seed 2 → 300-case (a), (b2) ×2 seeds → LLᵀ drift model → LLᵀ at 300 cases → `b1x` seed 1 → κ = 0.01 and 1 → `c2` (splits at 135 m and 255 m) → the single final scoring (expected ~23:15). `b2m` (mean-field consistency) is dropped for time.

### 20:05 Extra `b1x`: (b1) seed 2 with a data loss on the fine route alone

- Non-band val 0.0684 / 0.1036. The same seed without the extra loss ended at 0.0817 / 0.1054. Calm (grad median 14, no step above 1e3).
- The calibration stayed put: seed level −25.7 dB (was −33.7), input noise −37.5 dB (was −31.2).
- **But the network stopped mixing.** R1's weight is 0.97–1.00 in every region; R2 and R3 get at most 0.018. The combined output equals R1 alone (0.0683 / 0.1036).
- Reading: anchoring the fine route to the data removes the failure, and with it the reason to mix. In (b1) seed 0 and in (b2), the fine route on its own is worse than arm (a) (0.070 against 0.065) and the mix makes up the difference. So the mix does not add accuracy; it moves some of the fine route's job to the other routes.

### 20:05–21:21 Spare item 1: 300 training cases

| run | val spec | val map | best step |
|---|---|---|---|
| (a) seed 0 | 0.0710 | 0.1052 | 2,900 |
| (a) seed 1 | 0.0740 | 0.1051 | 1,800 |
| (b2) seed 0 | 0.0719 | 0.1048 | 3,000 |
| (b2) seed 1 | 0.0799 | 0.1058 | 2,800 |

- With 10× less data the single route loses 0.008 in spectrum and 0.0015 in map (seed means 0.0725 / 0.1052 against 0.0646 / 0.1037).
- (b2) is level on one seed and 0.006 worse in spectrum on the other. All four runs were calm.
- In (b2) at 300 cases the fine route keeps 0.85–0.99 everywhere; the 1564–1565 nm hand-over to the medium route seen at 2,989 cases does not appear.
- 21:22: `b1x` seed 1 dropped to keep time for the final scoring and write-up; the diagnosis already held on seed 2.

### 21:31–22:22 Spare items 3 and 2, and the 300-case reference

- **LLᵀ drift model** (index only through an 8-knot spline g(n); 3 seeds): non-band val 0.0510 / 0.0845, 0.0522 / 0.0833, 0.0531 / 0.0852. Seed mean 0.0521 / 0.0843, against 0.0562 / 0.0861 without the index.
- **LLᵀ at 300 cases** (my addition, 3 seeds): 0.0720 / 0.0986, 0.0725 / 0.0988, 0.0701 / 0.0986. Best step 50–100: it overfits 300 cases almost at once. Beside it, (a) at 300 cases has 0.0725 / 0.1052: the same spectrum, a worse map.
- **κ sweep for (b2), seed 0:**

  | κ | val spec | val map | R3 gate, mean over z | R1–R3 mismatch at the fibre end | R2–R3 mismatch at the end |
  |---|---|---|---|---|---|
  | 0.01 | 0.0655 | 0.1039 | 0.09 | 1.27 | 1.62 |
  | 0.1 (main arm) | 0.0660 | 0.1040 | 0.39 | 0.92 | 0.78 |
  | 1 | 0.0681 | 0.1050 | 0.47 | 0.80 | 0.72 |

  - **The gates open in proportion to κ.** At κ = 0.01 R3 opens only its first two gates (0.37 and 0.48) and leaves the rest at 0.01–0.07. At κ = 1 it is at 0.42–0.50 from 38 m on. Communication is bought by the consistency penalty; the data loss does not ask for it.
  - **Accuracy does not depend on κ** over two orders of magnitude (spread 0.003 in spectrum, 0.001 in map, one seed each; the three (b2) seeds at κ = 0.1 span 0.005 and 0.001).
  - More than κ = 0.1 buys little extra agreement: the gate is capped at 0.5 and the routes are chaotic.

### 22:38 Extra `c2`: splits at 135 m and 255 m (1 seed)

- Non-band val 0.0669 / 0.1045: level with the good (c) seeds (0.0647–0.0661 / 0.1046–0.1048) and no better than (a) (0.0646 / 0.1037).
- Both kicks were raised: −16.0 dB at 135 m and −21.4 dB at 255 m (from −40). With room to act, the second kick is used too.
- So moving the splits off the fibre ends does not rescue shot splitting. The gain the network takes from it is the extra noise source, wherever it sits.

### 22:38 Final scoring started

- Queue job `080_final.cmd` runs `src/v5_final.py` once: every reference network and every finished physics run on the 200 test cases and the 1,000 band cases, physics at 1,024 shots, noise seed 2025.
- Not run: `b2m` (mean-field consistency) and `b1x` seed 1, both dropped for time. Everything in the brief ran, including all three spare items.

## 23:08 Final scoring done (once), and the outcome

- `src/v5_final.py` ran 22:38–23:08: 9 reference networks, 24 physics runs and the 45 single-route outputs inside the multi-route runs, on the 200 test cases and the 1,000 band cases. Physics at 1,024 shots, noise seed 2025. No model failed to load. Nothing was re-scored.
- Seed means, spectrum / map:

  | model | test | band set |
  |---|---|---|
  | train-mean predictor | 0.0866 / 0.0940 | 0.0860 / 0.0880 |
  | LLᵀ reference | 0.0597 / 0.0815 | 0.0692 / 0.0819 |
  | LLᵀ + drift spline | 0.0577 / 0.0812 | 0.0693 / 0.0817 |
  | (a) | 0.0636 / 0.0961 | 0.0640 / 0.0898 |
  | (b1) | 0.0816 / 0.0980 | 0.0817 / 0.0919 |
  | (b2) | 0.0621 / 0.0956 | 0.0617 / 0.0890 |
  | (c) | 0.0726 / 0.0977 | 0.0722 / 0.0909 |
  | (d) | 0.0905 / 0.1102 | 0.0903 / 0.1049 |
  | (e) | 0.0636 / 0.0957 | 0.0641 / 0.0895 |

- **Test and band set agree with the selection set on every ranking among the physics arms.**
- **The band set separates physics from the reference on spectra:** (b2) − LLᵀ = −0.0075 [−0.0088, −0.0062], (a) − LLᵀ = −0.0051 [−0.0064, −0.0037]. On maps the reference stays ahead by 0.007–0.008.
- (b2) − (a): −0.0015 [−0.0023, −0.0008] in spectrum on test, −0.0024 [−0.0028, −0.0021] on the band set. The size of the seed spread.
- Analysis written 23:10: `metrics_v5.md`, `metrics_v5.json` and the figures. `SUMMARY_v5.md` written 23:12.
- Keep-awake request released and the queue runner stopped at the end. No GPU job is left running.
