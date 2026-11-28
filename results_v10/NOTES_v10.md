# v10 live notes: testing the original multi-resolution idea properly

Started 2026-11-16 15:57:52 (system clock). **Hard stop 2026-11-17 01:27:52** (9.5 h); target end ~00:58.
Data protocol as v5–v9: 2,989 non-band training cases, selection only on the 70 non-band val cases, test (200) and band set (1,000) scored once at the end.
Base recipe = v9 final configuration (trace shift, branch trainable at 0.3× lr, loss spec + 4 map + 3 slope, fixed-reference DEL λ 0.1, γP0 prior, sinc pulses, one-sided ASE, learned detector response, 96-knot drift), starting from J_s0 (the v9 seed-run start).

## Setup (15:58–16:11)
- Keep-awake until 01:40; queue `src/v10_runner.py` (deadline 00:50).
- New code: `src/v10_s0.py` (S0), `src/v10_model.py` (routes on arbitrary layer boundaries; single / coarse-fine-residual / adaptive modes; D1 detector branch; D2 latents), `src/train_v10.py`.
- CPU smoke test of single, cfr and adapt modes passed.

## S0 (16:04–16:08, no training; `s0.json`, `route_ablation.png`, `surprise_maps.png`)

**1. Route ablation** (val, 1,024 shots). "pool without" = route still propagates and talks at the sync points, left out of the pool; "remove" = route gone from pool and communication.

| model | all | pool w/o R1 | pool w/o R2 | pool w/o R3 | remove R1 | remove R2 | remove R3 | R1 alone | R2 alone |
|---|---|---|---|---|---|---|---|---|---|
| L1_s0 map skill | +0.250 | | | +0.250 | | | +0.237 | −0.071 | −0.055 |
| V9F_s1 map skill | +0.226 | +0.118 | +0.022 | +0.226 | +0.070 | −0.019 | +0.207 | −0.078 | +0.050 |
| V9F_s2 map skill | +0.233 | +0.116 | +0.023 | +0.233 | +0.065 | −0.011 | +0.216 | −0.095 | +0.083 |
| J_s0 map skill | +0.015 | −0.020 | −0.053 | +0.015 | −0.027 | −0.089 | +0.012 | −0.125 | −0.020 |

(full L1 rows in `s0.json`.) Check: the per-route loop reproduces the model's own forward (max map difference 1e-6).
- **The current routes matter, but only together.** Each route alone is poor (map skill −0.13 to +0.08); the pooled pair R1 + R2 with communication gives +0.23–0.25. R2 carries the pool (dropping it costs ~0.2 skill), R1 adds ~0.11, R3 has pool weight 0 but helps through the gate communication (removing it costs ~0.015–0.02 skill and ~0.0015 spectrum).
- In J_s0 (the v10 starting point) R2 alone (spec 0.0709, skill −0.020) is far better than R1 alone (0.0967, −0.125). **v10 routes are mapped from J_s0's R2** (agent decision, ASSUMPTIONS 165).

**2. Surprise maps on L1** (R3 = 20 coarse segments vs R1, standalone, 8 bands of the MI band):
- (a) coarse DEL residual: low and flat to 289 m, then ×1000 in every band. R3's gates were open (0.5) over the second half in training, so standalone its late learned corrections break the equations; artifact, not physics.
- (b) local one-segment disagreement: rises ×3.7 at 135 m (change point segment 7), highest on the idler side 1560–1568 nm and the far seed side 1545–1550 nm, low next to the pump.
- (b') accumulated disagreement: grows steadily to ~100 m, flat, rises again after 290 m.
- (c) local benefit of substituting the fine step in R3-alone: small almost everywhere and **negative** at 115–170 m on the idler side. R3 alone is broken (val spectrum RMSE 1.14), and its later layers compensate its own earlier errors, so a locally better step makes the output worse.
- Rank correlations with the local benefit: DEL −0.10, local disagreement −0.12, accumulated −0.04 (per segment: 0.00, +0.06, +0.10). **No surprise signal predicts where the fine route helps a co-adapted coarse route.** DEL and local disagreement agree with each other (+0.48).
- Fine-route spectral entropy rises 0.7 → 1.5 between 60 and 135 m and slowly after; shot-to-shot fluctuation peaks at ~100 m.

**3. Split point: z_s = 135 m** (134.75 m = 7 coarse segments). The local-disagreement change point and the end of the entropy rise coincide with the brief's default. The automatic choice by the "better" signal (DEL, 289 m) was overridden: both correlations are negative, and the DEL jump is the artifact above. "Low-entropy region" = [0, 135 m], "high-entropy region" = [135 m, 385 m].

## S0b — global knee (16:11– ), single route, uniform N layers, 2,000 steps, 768 shots, from J_s0 (R2 mapped)

All runs 2,000 steps, best step = last in every run (still improving at the end).

| N | step (m) | val spec | val map | map skill | pattern | DEL | params | GFLOPs / case | s / step |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 192.5 | 0.0749 | 0.1060 | −0.097 | 0.070 | 0.144 | 74,220 | 0.6 | 0.06 |
| 4 | 96.3 | 0.0601 | 0.0978 | +0.066 | 0.299 | 0.156 | 221,830 | 1.1 | 0.09 |
| 6 | 64.2 | 0.0571 | 0.0965 | +0.091 | 0.338 | 0.205 | 295,702 | 1.5 | 0.07 |
| 8 | 48.1 | 0.0568 | 0.0966 | +0.090 | 0.341 | 0.175 | 369,574 | 1.9 | 0.09 |
| **12** | 32.1 | 0.0555 | 0.0957 | **+0.107** | 0.362 | 0.118 | 591,056 | 2.8 | 0.11 |
| 16 | 24.1 | 0.0553 | 0.0956 | +0.108 | 0.360 | 0.092 | 812,538 | 3.8 | 0.10 |
| 20 | 19.3 | 0.0563 | 0.0960 | +0.102 | 0.352 | 0.087 | 960,282 | 4.5 | 0.15 |
| 39 (extra) | 9.9 | 0.0543 | 0.0948 | +0.123 | 0.381 | 0.084 | 1,920,149 | 8.8 | 0.19 |

- **N_knee = 12** by the brief's rule (smallest N within 0.005 of N = 20). The shape: a cliff below 4 layers (2 → 4: +0.16 skill), a shoulder 4 → 6 (+0.025), a plateau 6–8, a second step to 12–20, and N = 39 is better again (+0.016 over 12–16). Single-seed noise is ~0.005–0.01, so 12 vs 16 vs 20 are a tie.
- **Caveat: capacity grows with N** (one branch network per layer: 0.07 M at N = 2 to 1.9 M at N = 39). Part of the gain from 20 to 39 can be capacity, not step size; S4 (width-matched single route) separates the two.
- DEL residual falls with resolution (0.15–0.21 at 4–8 layers → 0.08–0.09 at 16–39).
- A single route at 2,000 steps (N = 12–39: +0.10–0.12) already matches where the three-route v9 chain was after its first stage (+0.128 after 3,000 steps), at a fraction of the cost (2.8–8.8 GFLOPs per case vs 31.8).

## S0c — regional knee (16:42– ), z_s = 135 m, other region at ~5 m steps; reference RF = 27 + 50 layers

| run | layers on [0, 135 m] (step) | layers on [135, 385 m] (step) | val spec | val map | map skill | params | GFLOPs / case | s / step |
|---|---|---|---|---|---|---|---|---|
| RF (reference) | 27 (5.0 m) | 50 (5.0 m) | 0.0540 | 0.0944 | +0.131 | 3,766,145 | 17.0 | 0.35 |
| RL1 | 1 (135 m) | 50 (5.0 m) | 0.0552 | 0.0952 | +0.116 | 3,690,665 | 13.8 | 0.26 |
| RL3 | 3 (45 m) | 50 (5.0 m) | 0.0549 | 0.0951 | +0.118 | 3,690,799 | 14.1 | 0.27 |
| RL9 | 9 (15 m) | 50 (5.0 m) | 0.0547 | 0.0951 | +0.118 | 3,691,201 | 14.8 | 0.29 |

- **Low-entropy region: flat.** 1, 3 or 9 steps over [0, 135 m] give the same val map skill (+0.116–0.118; gain from 1 to 9 steps +0.0016). The first 135 m can be taken in one step.
- RF is 0.013 better than all three, but RF has one more branch network (the 130–135 m layer has its midpoint past L/3; the RL runs' last low-region layer does not). So RF vs RL mixes step size with capacity; the regional knee of the low region is read from its own sweep (none needed), not from RF (ASSUMPTIONS 173).
- K39 (uniform 9.9 m, 1.92 M params) +0.123 vs RL9 (15 m then 5 m, 3.69 M) +0.118 vs RF (5 m, 3.77 M) +0.131.
| RH3 | 27 (5.0 m) | 3 (83.4 m) | 0.0585 | 0.0983 | +0.057 | 297,310 | 4.3 | 0.12 |
| RH9 | 27 (5.0 m) | 9 (27.8 m) | 0.0557 | 0.0959 | +0.103 | 740,140 | 5.9 | 0.14 |
| RH27 | 27 (5.0 m) | 27 (9.3 m) | 0.0552 | 0.0948 | +0.124 | 2,068,630 | 10.8 | 0.22 |

- **High-entropy region: steep.** 3 → 9 → 27 steps over [135, 385 m]: +0.057 → +0.103 → +0.124 (+0.067 over the sweep), against +0.002 for the low region. **The minimum useful step is much smaller in the high-entropy region:** the low region is fine with one 135 m step, the high region keeps improving down to ~9 m (and RF at 5 m is +0.131).
- Caveat in the other direction: every high-region layer carries a branch network, so the high sweep also triples the parameters (0.30 → 0.74 → 2.07 M). The low-region sweep (no branches) is a clean step-size test; the high-region one is step size + capacity. S4 addresses capacity.
- Regional knees by the brief's rule (within 0.005 of RF): low region none in range (all 0.013 below RF, see the RF caveat); high region none in range (RH27 is 0.008 below RF).

**17:41 knee decision** (`decisions.json`): N_knee = 12 → coarse route 4 segments (96 m, below the knee), fine route 6 sub-steps per segment = 24 total (2 × N_knee, 16 m steps), adaptive options 1 / 2 / 4 sub-steps. The fine route starts open (gate 0.5, others 0.1) in the segments after 135 m, because the high-region sweep gains +0.067 against +0.002.

## S1 (17:41– ), 4,000 steps, 768 shots, 1 seed, from J_s0
Queue: S1c control (v9 three-route pool, train_v7, 256 shots per route) → S1a (free gates + budget) → S1b (surprise gates) → S1d (adaptive sub-stepping) → decision.

**18:08 S1c control** (v9 three-route pool, 4,000 steps): val spec 0.0528, map 0.0926, **map skill +0.163** (best step 3700); 6.65 M params, ~32 GFLOPs / case, 0.36 s/step.

**18:20 S1a** (coarse-first, fine as residual, free gates per segment × band, budget 0.01·mean(g), fine starts open after 135 m): val spec **0.0524**, map **0.0908**, **map skill +0.196** (best step 3900); pattern 0.467; 1.40 M params, 6.4 GFLOPs / case, 0.17 s/step, peak 4.9 GB.
- **Beats the pooled control by +0.033 val map skill at a fifth of the parameters and FLOPs.**
- Learned gates (mean over val cases): closed in segment 1 (0–96 m; ≤ 0.24, mostly ≤ 0.04); open 0.3–0.9 in the bands around the pump and the near idler (1556.8–1562.8 nm) from 96 m on; closed in the far bands in the last segment. Rank correlation of gate with online surprise: +0.26.

## S2.5 plan (written 18:31, before any attempt runs) — agent additions

**A1. Pooling is the ingredient the v9 routes add.** S0 showed the v9 routes only work pooled. Hypothesis: a second resolution's shots in the pool help CFR too. Change: from the best S1 CFR state, also propagate the coarse-only trajectory and pool its shots with the corrected trajectory (learned weights, start 0.88 / 0.12); 3,000 steps. Control: the same state continued 3,000 steps unchanged (= the S2 control). Confirm: val map skill ≥ control + 0.005 with spectrum within +0.002. Refute: otherwise, or the pool weight on the coarse trajectory goes to ~0.

**A2. Closed-start gates trap the model below the knee.** Hypothesis: if the fine route starts fully open (0.9 everywhere) and the budget (raised to 0.03, ramped up over the first half) closes gates where the fine route does not pay, accuracy is at least as good as S1a and usage follows surprise better. Change: gate init 0.9 everywhere, μ 0.03 with a ramp over 50% of the run; 4,000 steps from J_s0. Control: S1a (same start, same steps). Confirm: map skill ≥ S1a + 0.005, or equal skill with fewer open gates and a higher gate–surprise rank correlation than S1a's +0.26. Refute: lower skill and no better correlation.

**A3. Static "resolution follows surprise".** S0c: the first 135 m needs no resolution, the rest does. Hypothesis: at an equal layer count, putting the layers where the surprise is beats uniform layers. Change: single route with 2 layers on [0, 135 m] and 22 on [135, 385 m] (11.4 m steps) vs uniform 24 layers (16 m); both 4,000 steps from J_s0. Confirm: regional ≥ uniform + 0.005 val map skill. Refute: otherwise. Caveat known in advance: the regional route has 22 branch layers vs 16 (more capacity). The uniform-24 run is also the "fine route alone" baseline for S1a (CFR with every gate at 1, minus the coarse route).

**18:34 S1b** (surprise-driven gates: g = sigmoid(α_b (log s − m_b) + c_b), s = online local disagreement): val 0.0531 / 0.0916, **map skill +0.181**; 1.40 M params, 6.4 GFLOPs, 0.21 s/step. Gates are set mostly by band: open 0.5–0.9 in the four bands around the pump (1553.8–1562.8 nm) in every segment, ~0 in the outer bands. Gate–surprise rank correlation +0.30.
**18:51 S1d** (adaptive sub-stepping 1 / 2 / 4 per coarse segment, softmax over surprise features, budget ∝ expected sub-steps): val 0.0547 / 0.0911, **map skill +0.191** (best step 4000); 1.40 M params, 6.4 GFLOPs counted (all three refinements are computed: soft mixture), 0.25 s/step. Expected sub-steps 1.8–2.3 per segment during training.

**S1 decision** (val map skill): S1a +0.196 > S1d +0.191 > S1b +0.181 > S1c +0.163. **Coarse first with the fine route as a gated residual beats the pooled three-route model in every form tried.** S2 runs on S1a.

## S2 (18:51– ), on S1a, 3,000 steps each, matched control S2_ctl (S1a continued, nothing added)

| run | val spec | val map | map skill | vs control | params | s / step |
|---|---|---|---|---|---|---|
| S2_ctl (S1a + 3,000 steps, nothing added) | 0.0489 | 0.0877 | +0.250 | | 1,403,319 | 0.21 |
| S2_D1 (+ per-shot detector branch, L2 budget) | 0.0487 | 0.0878 | +0.247 | −0.003 | 1,408,681 | 0.17 |
| S2_D2 (+ per-acquisition offset / jitter scale / gain latents), seeds-only | 0.0502 | 0.0878 | +0.249 | −0.001 | 1,409,021 | 0.17 |
| S2_D2 diagnostic (latents from the measured spectrum) | 0.0459 | 0.0867 | | | | |

**19:21 S2 decision: neither D1 nor D2 passes** (+0.005 needed). The gain over S1a is all extra training. The surprise capacity added in the measurement is not used to predict from the seeds; D2's latents help only when the measured spectrum is given (diagnostic).
- **S2_ctl = v9 L1 on val** (0.0489 / 0.0877 vs 0.0495 / 0.0877) after 7,000 steps from J_s0 instead of 17,000, with 1.4 M params instead of 6.6 M and ~6.4 instead of ~32 GFLOPs per case.

- **D2 latents did not collapse**: encoder means on val, in prior sd: offset 0.59 (≈ 0.29 px RMS per case), gain 0.17 (≈ 0.8%), jitter scale 0.06 (collapsed). With per-acquisition offsets available the learned shot-to-shot jitter falls from 0.59 px (control) to 0.25 px: part of what the v8/v9 models treat as shot-to-shot jitter is a per-acquisition offset. Diagnostic map skill +0.267 vs +0.249 seeds-only.

## S2.5 (19:21– ) — agent additions, hypotheses written at 18:31 above

**19:34 A1 (pool the corrected trajectory with the coarse-only one), from S1a, 3,000 steps — REFUTED.** Val 0.0492 / 0.0876, map skill +0.252 vs control (S2_ctl) +0.250: +0.002 < 0.005. The learned pool weight of the coarse-only trajectory went from 0.12 to **0.002**: the model does not want the second resolution's shots. Cost +17% FLOPs (7.5 vs 6.4 GFLOPs), 0.24 vs 0.21 s/step. The pooling benefit of the v9 routes does not carry over once the fine route enters as a gated residual.

**19:48 A2 (fine route starts open 0.9, budget μ 0.03 ramped over the first half), from J_s0, 4,000 steps — REFUTED.** Val 0.0514 / 0.0910, map skill +0.192 vs S1a +0.196 (−0.004). Gates pruned 0.9 → 0.40 mean (S1a 0.28): more open, not fewer. Gate–surprise rank correlation +0.37 (S1a +0.26): usage follows the surprise better, but by the criterion written in advance (fewer open gates and better correlation, or +0.005 skill) it fails. Better spectrum (0.0514 vs 0.0524). Final gate map: open around the pump/near idler (1553.8–1562.8 nm) in segments 2–4; in segment 1 two isolated bands stay open (1547.9 and 1553.8–1559.8).

**Usage vs surprise with training:** gate–online-surprise rank correlation S1a +0.26 (4,000 steps) → S2_ctl +0.46 (S1a + 3,000 steps) ; A1 +0.41 ; S1b +0.30 ; A2 +0.37. The gates line up with the surprise more the longer they train.

**20:09 A3 (static regional resolution at equal layer count), from J_s0, 4,000 steps — REFUTED (opposite sign).**

| run | layers | val spec | val map | map skill | params | GFLOPs | DEL |
|---|---|---|---|---|---|---|---|
| A3_reg | 2 on [0, 135 m] + 22 on [135, 385 m] (11.4 m) | 0.0528 | 0.0923 | +0.168 | 1,624,192 | 6.4 | 0.151 |
| A3_uni | 24 uniform (16 m) | 0.0518 | 0.0914 | +0.184 | 1,181,764 | 5.5 | 0.098 |

- Putting the layers where S0c found the surprise is **worse by 0.016** at the same layer count, even with 37% more branch capacity. The 67 m steps in the first 135 m cost more than the finer high-region steps gain once the high region already has ~16 m steps. (In S0c the high region was at 5 m when the low region was coarsened.)
- **A3_uni = "fine route alone" for S1a** (24 uniform layers, no coarse route, no gates): +0.184 vs S1a +0.196. The gated coarse-fine combination adds +0.012 over its own fine route, for +0.22 M params and +0.9 GFLOPs.

**S2.5 summary: three attempts, three refutations** (A1 pooling +0.002, A2 fine-first pruning −0.004, A3 static regional −0.016 vs their controls). Nothing replaces S1a in S3.

## S3 (20:09– ): S1a configuration (coarse 4 × 96 m, fine 6 sub-steps per segment, free gates per segment × band, budget 0.01, open after 135 m), no D arm (neither passed), 2 seeds × 6,000 steps from J_s0

**20:31 S3_s0**: val 0.0494 / 0.0887, map skill **+0.232** (best step 5800/6000); 1.40 M params, 6.4 GFLOPs, 0.21 s/step. Gates by segment at the end 0.03 / 0.36 / 0.34 / 0.24.
**20:53 S3_s1**: val 0.0499 / 0.0885, map skill **+0.237** (best step 6000). **S3 two seeds: +0.232 / +0.237** (mean +0.235, spread 0.005).

## S4 (20:53– )
**B** = single route, 24 uniform layers (2 × N_knee, 16 m), branch widened ×1.189 so the parameter count matches S3 (1,410,116 vs 1,403,319, +0.5%); 4,000 steps from J_s0 (equal steps to S1a, equal params to S1a/S3). Filters were not widened (33 taps per layer; ~70 parameters per layer, negligible). Then OPTIONAL **D_ens** = three routes of 24 layers each (mapped from J_s0's R1 / R2 / R3), shots pooled, 256 per route, 4,000 steps.
**21:03 B**: val 0.0511 / 0.0913, map skill **+0.186** (best step 3900); 1,410,116 params, 5.9 GFLOPs, 0.14 s/step. Against S1a (equal steps, equal params): **map skill −0.010, spectrum −0.0013 (better), FLOPs −8%.** The coarse-first, gated fine residual beats a single route of the same capacity on maps, not on spectra.
**21:25 D_ens** (OPTIONAL ensemble control: three 24-layer routes mapped from J_s0's R1 / R2 / R3, pooled, 256 shots each): val 0.0515 / 0.0921, map skill **+0.173**; 3.54 M params, 16.4 GFLOPs, 0.33 s/step. Same-resolution pooling beats the multi-resolution pool S1c (+0.163, at 4,000 steps) and loses to S1a (+0.196) at 2.5× the params and FLOPs.

**21:26** Dry run of `src/v10_final.py` on val data (64 shots; no test or band labels): 23 entries, only the expected failure (S1c has no val cache in the dry run). Real final scoring queued.

## FINAL (21:27– )
Scored 21:26–21:35 (24 entries, no failures; `final/results_final.json`, extra pairs `final/paired_extra.json`). Key held-out differences (raw RMSE, 95% interval):
- S1a − S1c (equal steps): test map −0.0015 [−0.0023, −0.0008], band map −0.0006 [−0.0009, −0.0003]; band spectrum +0.0014 [+0.0005, +0.0022].
- **S1a − B (equal steps and params): test map −0.0004 [−0.0011, +0.0002], band map 0.0000; spectrum +0.0018 test, +0.0019 band (B better).** The +0.010 val lead of S1a over B does not hold on held-out data.
- S3 mean − v9 L1: maps +0.0003 test, −0.0004 band (both across zero); spectrum +0.0036 test, +0.0031 band.
- S3 mean − S1c: map −0.0035 test, −0.0015 band.
- D1 / D2 / A1 − S2_ctl: maps within ±0.0002 (tie). A2 − S1a: map +0.0009 / +0.0005 (worse). A3_reg − A3_uni: +0.0011 / +0.0010 (worse). D_ens − S1c: −0.0006 / −0.0007 (better).

**21:37 closed.** `SUMMARY_v10.md`, `metrics_v10.md`, figures written. Keep-awake released and queue runner stopped. Nothing dropped from the brief; OPTIONAL D was run.

## Follow-up (after the run, no training): entropy of the three pooled same-resolution routes (D_ens; `src/v10_ens_entropy.py`, `ens_entropy.json`)
70 val cases, 1,024 shots, same noise for all three routes. All three have 24 × 16 m layers; they differ only in where they were mapped from.

| route (mapped from J_s0) | pool weight | alone: val spec / map, map skill | output entropy, 0.5 log det cov (vs route from R2) | spectral entropy at 135 m / end | fluctuation peak (z) |
|---|---|---|---|---|---|
| from R1 | 0.32 | 0.0737 / 0.1011, +0.003 | **+10.8 nats, higher in 70 / 70 cases** (~14% wider per pixel) | 1.28 / 1.70 | 0.375 (112 m) |
| from R2 | 0.67 | 0.0592 / 0.0960, +0.101 | reference | 1.08 / 1.62 | 0.364 (128 m) |
| from R3 | 0.005 | 0.2110 / 0.1258, −0.545 | −36.2 nats (0 / 70 higher) | 0.71 / 0.91 | 0.456 (385 m) |

- Same pool weights as the multi-resolution v9 pool (0.33 / 0.67 / 0.00) although the resolutions are now equal: the v9 pattern comes from what the routes inherited, not from their step sizes.
- The weight-1/3 route is the broader, higher-entropy, less accurate one; its mean spectrum differs from the main route's by ~80% (relative RMS), which feeds the pool's between-route covariance term. The third route collapsed.
