# v6 live notes: bridging the multi-route network and LLᵀ for the maps

Run window: 2026-11-12 23:36 → hard stop 2026-11-13 11:36 (system clock). Choices: `ASSUMPTIONS.md` items 109 onward.

## Goal and plan

The physics networks lose to LLᵀ on maps everywhere (v5 band set: 0.0890 against 0.0819) but win on band-set spectra (0.0617 against 0.0692). v6 tries to join them, in two directions:

1. **Bridges on frozen physics** (cheap, first): an LLᵀ map network that takes the trained (b2) or (a) network's output, as an additive correlation component and/or as input features. Spectrum = physics + learned residual.
2. **The open multi-route ideas, from scratch, each a v5-style run:**
   - parareal: coarse predicts, fine fills in each segment from the coarse state, gated per segment;
   - pooled shots: the three routes' shots form one sample;
   - single network, three ways through it (per-path corrections);
   - shared first 96 m;
   - joint physics + LLᵀ, trained end to end.
3. Cache each new physics network and refit the best bridge on it, so the question "does a better multi-route network give a better bridge?" gets an answer.

## 23:36–23:50 Setup

- Keep-awake held to 11:50; queue runner `src/v6_runner.py` (one GPU job at a time), no new job after 11:00.
- Code: `src/v6_common.py`, `src/v6_cache.py`, `src/v6_bridge.py`, `src/train_v6.py`. All arms and two bridge variants passed CPU smoke tests.
- **The parareal arm needed a conservation law to start sanely** (assumption 111). Naively, its correction injected out-of-band energy (4× the coarse route's), chaos 9.3, gradients 1,000× normal. Restricting the correction to the MI band and rescaling each corrected state to the coarse step's energy gives chaos 4.1 and normal gradients.

  | correction | data-loss gradient at start | chaos | out-of-band power |
  |---|---|---|---|
  | none (coarse only) | 22 | 3.4 | 56 |
  | full, gate 0.88 | 13,600 | 8.7 | 183 |
  | MI band only | 660 | 5.4 | 112 |
  | energy-conserving | 66 | 4.9 | 82 |
  | MI band + energy-conserving (used) | 49 | 4.1 | 58 |

## 23:37–00:05 Physics statistics cached

v5 (b2) seeds 0–2 and (a) seeds 0–2, every case of train / val_nb / test / band, 1,024 shots: 6.5 min per (b2) network, 2 min per (a) network.

## 00:05–00:24 Bridges on frozen (b2): in-range, the physics adds nothing to the maps

Non-band val, seed mean ± spread (v5 LLᵀ reference: 0.0562 / 0.0861; v5 (b2) alone: 0.0630 / 0.1031):

| bridge on (b2) | spectrum | map | weight a of the physics map (start 0.5) |
|---|---|---|---|
| LLᵀ map (seeds), physics spectrum + residual | 0.0560 ± 0.0016 | 0.0872 ± 0.0005 | — |
| physics map + LLᵀ (seeds) | 0.0558 ± 0.0009 | 0.0870 ± 0.0003 | 0.48–0.54 |
| LLᵀ map (seeds + physics features) | 0.0553 ± 0.0011 | 0.0900 ± 0.0009 | — |
| physics map + LLᵀ (seeds + physics features) | 0.0546 ± 0.0029 | 0.0899 ± 0.0013 | 0.37–0.41 |
| LLᵀ map from physics features only | 0.0583 ± 0.0033 | 0.0917 ± 0.0017 | — |
| physics map + LLᵀ (physics features only) | 0.0570 ± 0.0034 | 0.0913 ± 0.0012 | 0.37–0.53 |

- **The physics map as an additive component is neutral.** Its weight stays near where it started, and the map error equals the pure LLᵀ head's.
- **The 164 raw physics features hurt the map by 0.003** (overfitting: 2,989 cases, 170 inputs). From physics features alone the head still beats the physics map (0.092 against 0.103) and the train mean (0.101), but not the seeds.
- **Spectra: physics + residual is level with the reference in range** (0.0546–0.0560 against 0.0562).
- **This is the in-range picture only.** The physics' advantage in v5 was outside the training range (band-set spectra). Whether any bridge keeps that advantage for the maps can only be seen in the final scoring. Selection stays on the non-band val cases, so all variants are scored.
- **Added (00:25):** physics features compressed to 8 principal components (fitted on train), to test whether the overfitting, not the physics, is what hurt. Also two bridges on the single-route (a) physics.

## 00:52 Parareal, seed 0: the gates do what the idea says, the accuracy does not follow

- Non-band val 0.0736 / 0.1044 (v5 (b2) seed 0: 0.0660 / 0.1040; (a) seed 0: 0.0655 / 0.1041). Stable (gradient median 7.9), 28 min, 8.2 GB.
- **Learned fine-correction gate per 19 m segment:**

  | segment end (m) | 19 | 38 | 58 | 77 | 96 | 116 | 135 | 154 | 173 | 192–385 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | gate g | 0.41 | 0.53 | 0.88 | 0.76 | 0.14 | 0.00 | 0.62 | 0.90 | 0.87 | 0.00 |
  | one-segment surprise | 0.041 | 0.192 | 0.206 | 0.158 | 0.075 | 0.043 | 0.031 | 0.051 | 0.048 | 0.005–0.013 |

  - The network keeps the fine route over the first 173 m and switches it off for the rest of the fibre: past 190 m the output is the coarse route alone.
  - Where it keeps the fine route is where the surprise is high: up to 0.21 at 38–77 m, against 0.005 after 190 m, where fine and coarse steps from the same start agree over a segment.
  - This is the user's picture: fine steps where the dynamics is unexpected (the early, strong-pump stretch where MI builds up), coarse steps where it is expected. It is also where v4's learned spacing put its resolution (30–80 m).
- **But the spectrum is 0.008 worse than one 77-layer route.** The coarse sweep alone gives 0.0906 / 0.1072, so the corrections do help, but not enough to match a full fine route.
- DEL residual: fine pieces 0.014, coarse route 0.064. The coarse route's learned Kerr term δ = +0.20 (v5 (b2) R3: +0.13).

## 00:55–01:07 More bridges

| bridge | spectrum | map |
|---|---|---|
| on (b2): LLᵀ map (seeds + 8 physics components) | 0.0557 | 0.0900 |
| on (b2): physics map + LLᵀ (seeds + 8 physics components) | 0.0555 | 0.0897 |
| on (b2): LLᵀ map from 8 physics components only | 0.0603 | 0.0955 |
| on (a): physics map + LLᵀ (seeds) | 0.0552 | 0.0864 |
| on (a): physics map + LLᵀ (seeds + 8 physics components) | 0.0577 | 0.0909 |

- Compressing the physics features to 8 components does not remove the loss: any physics input costs ~0.003 in map. So it is not just the number of inputs. My reading: the physics features are a smooth function of the seeds that the network fits instead of the finer seed dependence, and early stopping then catches it sooner (best steps 250–500 against 750).
- **In range, every bridge is at best level with the LLᵀ reference** (best: physics map + LLᵀ on seeds, on (a) 0.0552 / 0.0864 and on (b2) 0.0558 / 0.0870, against 0.0562 / 0.0861).

## 01:33 Joint physics + LLᵀ, seed 0: the head takes over and the physics stops being physics

- Bridged output on non-band val: 0.0577 / 0.0882 (still improving at step 3,000; the head is trained at batch 4). The frozen-physics bridge reaches 0.0558 / 0.0870 with a full head budget.
- **The physics part alone degraded to 0.120 / 0.111**: a worse spectrum than the train-mean predictor (0.082) and a worse map than v5's (b2) (0.103). Its seed level fell to −29.6 dB and its own chaos score to 1.9.
- Reading: with the loss only on the joint output, backpropagation hands the blame to the more flexible part. The LLᵀ head can fit almost anything, so the physics is free to drift. Its spectrum is then only a starting point for the head's residual. That throws away exactly what the bridge was for: the physics' ability to extrapolate.
- **Change for the remaining joint seeds (`J2`, 2 seeds):** the same model plus a data loss on the physics output alone (weight 1), so the physics must explain what it can and the head takes the rest. `J_s0` is kept as a 1-seed result.

## 01:58 Pooled shots, seed 0: the routes cooperate, and the medium route leads

- Non-band val 0.0604 / 0.1028: the best physics spectrum so far (v5 (b2) seed mean 0.0630, (a) 0.0646; (b2) seed 0 0.0660). Map level with (b2). Stable, 25 min.
- **Learned pool weights: R1 0.39, R2 0.60, R3 0.01.** With field mixing (v5 (b2)) the fine route kept 0.92–0.97.
- **The pool beats every route in it.** Each route alone: R1 0.0778 / 0.106, R2 0.0703 / 0.106, R3 0.120 / 0.110; pooled 0.0604 / 0.1028. A mixture of two route distributions fits the data better than either one. In v5 the field mix gained only 0.002 over its own fine route.
- The coarse route's gates still open (mean 0.33), but its pool weight is 0.01: it is only a student here.

## 02:23 Single network, three ways through it, seed 0: it trains now, but it is behind

- Non-band val 0.0693 / 0.1051. v5's arm (d) (shared parameters, no per-path corrections, coarse routes allowed to move the shared network) was unstable on both seeds (82% of steps above 1e3). Here: gradient median 3.9, 5% of steps above 1e3, chaos 2.8. **Making the shared network the fine route's alone, and giving each coarse route only a small per-path correction, fixes the instability.**
- But it is 0.005–0.006 behind (a) and (b2) in spectrum, and its maps are no better.
- Learned per-path corrections (the "rule" each coarse path uses to read the shared layers):
  - R2 (39 layers): Kerr correction −0.16 to −0.22 over the first 100 m, ~0 after; Kerr scale −0.085.
  - R3 (20 layers): Kerr −0.04 to −0.12 over the first 60 m, then +0.08 to +0.13; dispersion correction 0.15 rms.
  - So the coarse paths learn a weaker Kerr effect early, where the pump is strong and a merged step over-rotates the phase, which is the effective-Lagrangian picture of the user's v4 note.
- Output weights: the fine route holds 0.94 near the pump, 0.52–0.55 at 1564–1565 nm (v5 (b2): 0.75–0.78).

## 02:50 Parareal, seed 1: same gate pattern, normal accuracy

- Non-band val 0.0653 / 0.1033, level with (a) and (b2) (seed 0 was 0.0736 / 0.1044). Coarse sweep alone 0.1315 / 0.1111.
- Gates: 0.47, 0.02, 0.31, 0.24, 0.19, 0.01, 0.80, 0.89 over the first 154 m, then 0.00 from 173 m to the end. Surprise 0.05–0.17 over the first 154 m, 0.006–0.02 after.
- **Both seeds switch the fine route off for the second half of the fibre.** Both keep it at the start and around 135–154 m (the second stretch is where the learned branch starts, layer 51 of 154 in v5 terms, ~128 m).

## 03:16 Joint with the physics also fitting alone (J2), seed 0

- Bridged output 0.0570 / 0.0882; physics part alone 0.0713 / 0.1050 (v5 (b2) seed 0 alone: 0.0660 / 0.1040).
- With the extra physics-alone loss the physics stays physical: seed level −26.4 dB, noise −37.0 dB, both at the v5 values (J seed 0 had drifted to −29.6 dB).
- The joint output is no better than the frozen-physics bridge with a full head budget (0.0558 / 0.0870). Training the two together gains nothing in range.
- 03:17: dropped the second shared-trunk seed (`T_s1`) to protect time for caching, bridge refits and the final scoring.

## 04:06 Second seeds of pooled shots and the single network

- **Pooled shots, seed 1: 0.0591 / 0.1014**, the best physics network so far on both outputs (map skill −0.003, i.e. level with the train-mean map, where every earlier physics network was below it). Pool weights R1 0.50, R2 0.49, R3 0.007. Again the pool beats each route alone (R1 0.0720 / 0.104, R2 0.0665 / 0.105).
- **Single network, seed 1: 0.0653 / 0.1034**, level with (a) and (b2) on this seed; calm (gradient median 5.3, no step above 1e3).

## 04:55 Parareal seed 2 and J2 seed 1

- **Parareal seed 2: 0.0678 / 0.1035.** Gates: 0.02, 0.02, 0.04, 0.01, 0.01, 0.00, **0.94, 0.96**, then 0.00 to the end. This seed does not use the fine route early, although the surprise there is as high as on the other seeds (0.10 at 38–77 m).
- **What is reproducible over the 3 parareal seeds:** the fine correction is used at 135–154 m (gate 0.62–0.96 on all three) and switched off from 173–192 m to the end. The early stretch (19–96 m) is used by seeds 0 and 1 only.
  - 135–154 m is exactly where the learned branches start (layer 26 of 77 at 130 m for the fine route, layer 7 of 20 at 135 m for the coarse route). So the one place every seed needs the fine route is where the learned, non-Hamiltonian part switches on, not where the physics is most surprising. Same lesson as v4's DEL residual and v5's step-doubling profile.
- **J2 seed 1:** bridged 0.0581 / 0.0888; physics part alone 0.0820 / 0.1054, with 5.6% of steps above 1e3. The physics-alone loss keeps it closer to physics than J seed 0, but less well than on seed 0.

## 05:15 Pooled shots, seed 2: the clearest physics result of the run

- Seed 2: 0.0591 / 0.1016; pool weights R1 0.35, R2 0.65, R3 0.005; each route alone R1 0.0755 / 0.106, R2 0.0645 / 0.104.
- **Pooled shots over 3 seeds: 0.0595 ± 0.0008 / 0.1019 ± 0.0008**, against v5 (b2) 0.0630 ± 0.0026 / 0.1031 and (a) 0.0646 / 0.1037. All 3 seeds beat every v5 physics seed in spectrum, and all 3 are calm.
- On every seed the medium route carries 0.49–0.65 of the pool and the fine route 0.35–0.50; the coarse route is below 0.01. The pool beats each of its routes on every seed.

## 05:33 Shared first 96 m, seed 0 (1 seed)

- Non-band val 0.0682 / 0.1040: no better than (b2) or (a). Calm (gradient median 5.4).
- With the coarse routes reset to the fine route every sync point up to 96 m, the mismatch stays at 0.003–0.03 there and still grows to 0.95–1.39 (R1–R3) by the second half. The coarse route's gates hardly open afterwards (mean 0.08, against 0.39 in (b2)).
- Training finished at 05:33; caching of the new physics networks started.

## 06:49 Bridge refits on the new physics networks (physics map + LLᵀ on seeds)

| physics underneath | physics alone, val (spectrum / map) | bridge, val (spectrum / map) |
|---|---|---|
| v5 (b2) | 0.0630 / 0.1031 | 0.0558 / 0.0870 |
| v5 (a) | 0.0646 / 0.1037 | 0.0552 / 0.0864 |
| parareal | 0.0689 / 0.1037 | 0.0579 / 0.0872 |
| pooled shots | 0.0595 / 0.1019 | 0.0556 / 0.0866 |
| single network | 0.0673 / 0.1043 | 0.0568 / 0.0869 |
| J2 (physics part) | 0.0767 / 0.1052 | 0.0562 / 0.0861 |
| J seed 0 (degraded physics) | 0.1203 / 0.1114 | 0.0556 / 0.0854 |

(seed means; LLᵀ reference 0.0562 / 0.0861)

- **In range, the bridge does not care which physics is underneath.** Even the degraded J physics (spectrum 0.120 alone) gives a normal bridge, because the residual head corrects the spectrum and the LLᵀ head makes the map. A better physics network (pooled shots) does not give a better in-range bridge.
- So any value of the physics for the maps has to show outside the training range. That is the band set, scored once at the end.
- 06:49: caching each (b2) route's map separately for the per-route bridge; then the final scoring.

## 07:10 Per-route bridge, and the final scoring started

- Each (b2) route's own correlation matrix as a separate additive component, weighted per pixel and per route by the LLᵀ head: non-band val 0.0562 / 0.0869 (3 seeds), level with the single-component bridge.
- Learned route weights, mean over pixels and val cases (start 0.29 each): R1 0.37–0.43, R2 0.23–0.29, R3 0.23–0.24. The head leans toward the fine route's correlation structure, but the accuracy does not change.
- 07:10: `src/v6_final.py` started, the last job in the queue.

## 07:38 Final scoring done (once), and the outcome

- `src/v6_final.py`, 07:10–07:38: 47 bridge networks, 12 physics runs (plus their routes and the joint runs' physics alone), and H0 for six physics families, on the 200 test cases and the 1,000 band cases. v5 controls read from the v5 scoring, not re-scored. No failures.
- Test / band, spectrum / map:
  - LLᵀ reference: 0.0597 / 0.0815 | 0.0692 / 0.0819
  - bridge on pooled physics: 0.0563 / 0.0816 | 0.0626 / 0.0816
  - H0 pooled: 0.0598 / 0.0815 | 0.0608 / 0.0819
  - J2 (joint, physics also fits alone): 0.0595 / 0.0841 | 0.0665 / 0.0803
  - pooled physics alone: 0.0598 / 0.0946 | 0.0608 / 0.0881
- The band set confirms the in-range finding for the maps (the physics adds nothing to LLᵀ's maps through a frozen bridge) and the v5 finding for spectra (physics extrapolates better). The one exception is the joint training: best band maps (0.0803), worse test maps (0.0841).
- Analysis written 07:40; `SUMMARY_v6.md` 07:40–08:00. Queue stopped; keep-awake released at the end.
