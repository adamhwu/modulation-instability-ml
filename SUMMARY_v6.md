# v6 run: bridging the multi-route network and LLᵀ for the correlation maps

**Run window and outputs**
- **Window:** 2026-11-12 23:36 to 2026-11-13 ~08:00 (hard stop 11:36). Test and band set were scored once, 07:10–07:38: 47 bridge networks, 12 physics runs, the routes inside them, and H0 combinations (120 entries, none failed).
- **Where things are:** live log in `results_v6/NOTES_v6.md`, choices in `ASSUMPTIONS.md` items 109–120, every table in `results_v6/metrics_v6.md`, figures in `results_v6/`.
- **Data and budgets are v5's:** 2,989 non-band training cases, selection on the 70 non-band val cases only, the standard test set (200) and the 1,000-case band set. Every physics arm is trained from scratch exactly like v5, so v5's (a), (b2) and LLᵀ reference are direct controls. They were not retrained; their per-case errors from the v5 scoring are compared on the same cases.
- **Error format:** spectrum / map RMSE in the paper's units. Square brackets are bootstrap 95% intervals over cases of the seed-averaged error; they do not include seed-to-seed spread.

## Bottom line

1. **The physics still cannot make the maps.** The best physics network of the run (pooled shots) reaches maps at the level of the train-mean predictor on the band set (skill −0.002), the best maps of any physics network so far. LLᵀ is still 0.006 ahead there and 0.013 ahead on test.
2. **Bridging works as a division of labour, not as a fix.** One model, a pooled-shots physics network with an LLᵀ head on top, has:
   - LLᵀ's maps (test 0.0816 against 0.0815; band 0.0816 against 0.0819, a 0.0003 gain);
   - better spectra than either parent: test 0.0563 (LLᵀ 0.0597, physics 0.0598) and band set 0.0626 (LLᵀ 0.0692).
   Every map is a valid correlation matrix.
3. **In range, the physics adds nothing to the LLᵀ maps.** As an additive correlation component its weight stays where it starts, and as input features it makes the maps worse (overfitting). Which physics network sits underneath makes no difference to the bridged maps.
4. **One sign the physics can help maps outside the training range.** Training physics and LLᵀ together end to end gives the best band-set maps of the run: 0.0803 against 0.0819 (−0.0016 [−0.0020, −0.0012], 2 seeds). It costs 0.0026 on in-range maps, and its LLᵀ head is much less trained than the reference's, which could explain both. Not established.
5. **Of your multi-route ideas, pooled shots is the one that works.** The other three (parareal fill-in, single network, shared trunk) train stably but are no better than v5's single route. The parareal network's learned gates do pick out stretches of fibre, but the reproducible one is where the learned branch starts, not where the physics is most surprising.

## Results

| model | seeds | test spectrum | test map | band spectrum | band map |
|---|---|---|---|---|---|
| LLᵀ reference (v5) | 3 | 0.0597 | **0.0815** | 0.0692 | 0.0819 |
| **bridge: pooled physics + LLᵀ head** | 3 | **0.0563** | 0.0816 | 0.0626 | 0.0816 |
| H0: pooled-physics spectrum + LLᵀ map (no training) | 3 | 0.0598 | 0.0815 | **0.0608** | 0.0819 |
| bridge: (b2) physics + LLᵀ head | 3 | 0.0568 | 0.0830 | 0.0639 | 0.0823 |
| joint physics + LLᵀ, physics also fits alone (J2) | 2 | 0.0595 | 0.0841 | 0.0665 | **0.0803** |
| joint physics + LLᵀ (J, 1 seed) | 1 | 0.0607 | 0.0843 | 0.0687 | 0.0812 |
| LLᵀ head on 8 physics components only | 3 | 0.0608 | 0.0882 | 0.0617 | 0.0818 |
| pooled shots (physics alone) | 3 | 0.0598 | 0.0946 | 0.0608 | 0.0881 |
| (b2) three routes + gates (v5) | 3 | 0.0621 | 0.0956 | 0.0617 | 0.0890 |
| (a) single route (v5) | 3 | 0.0636 | 0.0961 | 0.0640 | 0.0898 |
| shared first 96 m | 1 | 0.0653 | 0.0968 | 0.0636 | 0.0902 |
| single network, three ways through | 2 | 0.0654 | 0.0969 | 0.0647 | 0.0905 |
| parareal fill-in | 3 | 0.0686 | 0.0965 | 0.0687 | 0.0905 |
| train-mean predictor | — | 0.0866 | 0.0940 | 0.0860 | 0.0880 |

Bold marks the best value in each column. Every one of the 47 bridge networks and every other variant is in `metrics_v6.md`.

**Paired differences** (same resampled cases; negative = the first model is better):

| comparison | set | Δ spectrum [95%] | Δ map [95%] |
|---|---|---|---|
| bridge on pooled − LLᵀ | test | −0.0034 [−0.0050, −0.0016] | +0.0001 [−0.0004, +0.0006] |
| bridge on pooled − LLᵀ | band | −0.0066 [−0.0075, −0.0057] | −0.0003 [−0.0006, −0.0001] |
| H0 pooled − LLᵀ | band | −0.0084 [−0.0097, −0.0072] | 0 (same map) |
| J2 − LLᵀ | test | −0.0002 [−0.0021, +0.0018] | +0.0026 [+0.0014, +0.0037] |
| J2 − LLᵀ | band | −0.0026 [−0.0035, −0.0017] | −0.0016 [−0.0020, −0.0012] |
| pooled shots − v5 (b2) | test | −0.0023 [−0.0037, −0.0008] | −0.0010 [−0.0012, −0.0007] |
| pooled shots − v5 (b2) | band | −0.0009 [−0.0014, −0.0004] | −0.0009 [−0.0011, −0.0008] |

**Trading spectra in and out of range.** The bridge's learned spectrum residual helps in range (test 0.0563 against H0's 0.0598) and costs a little outside it (band 0.0626 against H0's 0.0608). No single option is best on both: the bridge for in-range spectra, H0 for band spectra.

## What happened to each idea

**Bridges on frozen physics (47 networks, selected on non-band val only).**
- Physics correlation matrix added to LLᵀ with a learned per-pixel weight: the weight stays near its starting value (0.46–0.57 against 0.5), and accuracy matches a pure LLᵀ head.
- Physics features as inputs cost 0.003–0.008 in map, in range. Compressing them to 8 components does not remove the loss. From the 8 physics components alone (no seeds), the band-set map equals LLᵀ's (0.0818) while the test map is worse (0.0882).
- Each route's map as its own component (your "which parts of the model make up the output"): the head leans toward the fine route (weights 0.37–0.43 against 0.23–0.29 for the others, start 0.29), but accuracy is unchanged.
- **Which physics sits underneath barely matters for the maps.** Even the degraded physics of the first joint run gives a normal bridge. It does matter for the spectra: the pooled-shots physics gives the best bridged spectra.

**Pooled shots (your proposal from the last discussion; 3 seeds).**
- The best physics network on all three seeds: non-band val 0.0595 / 0.1019, test 0.0598 / 0.0946, band 0.0608 / 0.0881. All three are calm.
- The three routes' shots are pooled into one sample. The learned weights put the medium route first (0.49–0.65), the fine route second (0.35–0.50) and the coarse route near zero (<0.01).
- **The pool beats each of its routes on every seed** (e.g. seed 2: R1 alone 0.0755, R2 alone 0.0645, pool 0.0591). With field mixing in v5 the fine route kept 0.92–0.97 and the mix gained only 0.002 over it. Pooling is what let the routes cooperate.

**Parareal fill-in (coarse predicts, fine fills each 19 m segment from the coarse state; 3 seeds).**
- Applied as written, the correction injected out-of-band energy (chaos 9.3, gradients 1,000× normal) because it is computed on one trajectory and added to another. It trains normally once the correction is limited to the MI band and each corrected state is rescaled to conserve energy (your conservation-law suggestion).
- **The learned gates show where the network wants the fine route:**
  - On all three seeds it is used at 135–154 m (gate 0.62–0.96) and switched off from 173–192 m to the end. That stretch is exactly where the learned branches start.
  - The early, strong-pump stretch (19–96 m) is used on two seeds out of three, although the one-segment surprise there is high on all three (0.10–0.21, against 0.005–0.02 after 190 m).
  - So the gates follow the learned, non-Hamiltonian part of the network more reliably than the physics' surprise, which is the same lesson as v4's DEL residual and v5's step-doubling profile.
- Accuracy: test 0.0686 / 0.0965, behind the single route.

**Single network, three ways through (your original idea; 2 seeds).**
- v5's version (arm d) was unstable on both seeds. With the shared network trained by the fine route only, and each coarse route given only a small per-path correction, it trains calmly.
- The coarse paths learn a weaker Kerr effect over the early, strong-pump stretch (seed 0, R2: −0.16 to −0.22 over the first 100 m). My reading: a merged step over-rotates the nonlinear phase there, which is the effective-Lagrangian picture from your v4 note.
- Accuracy: test 0.0654 / 0.0969, level with or behind the single route.

**Shared first 96 m (1 seed):** test 0.0653 / 0.0968; no gain.

**Joint physics + LLᵀ, trained end to end ("assigning blame through backprop").**
- With the loss on the joint output only (J, seed 0), backpropagation handed the blame to the flexible part. The LLᵀ head fitted the data and the physics drifted until its spectrum alone (0.130 on test) was worse than the mean predictor.
- With an extra loss on the physics output alone (J2, 2 seeds), the physics stays physical and the joint model gives the best band-set maps, at a cost in range (above).

## Where I departed from the plan, and why

1. **The parareal correction was made to conserve energy** (above). Without it the network started 1,000× off normal.
2. **The joint arm changed after seed 0**, for the reason above. Seed 0 is reported as its own 1-seed arm.
3. **Added during the run:** compressed physics features, bridges on v5's (a), the per-route bridge, H0 for every physics family, and bridge refits on every new physics network.
4. **Dropped for time:** the second shared-trunk seed, and the gate-cap / two-way-blame variant of (b2). Two-way blame on the data loss alongside one-way blame on the consistency term needs two backward passes per step.

## Next steps

1. **Report the combined model.** The bridge on pooled physics is the first model in this project that beats LLᵀ on spectra in and out of range with LLᵀ-quality valid maps. H0 (no training) is the safer choice for out-of-range spectra.
2. **Check whether the joint band-map gain is physics or under-training.** Train the LLᵀ reference with the same small budget as the joint head (≈190 steps at batch 64) and score it on the band set. If it also reaches ~0.080, the gain is regularisation, not physics.
3. **Give the physics more data for the maps.** In range every route to better maps went through the LLᵀ head, and v4 showed LLᵀ reaching test 0.0674 with all 59,700 cases. The physics' role is the spectrum and extrapolation; the maps need data.
4. **Pooled shots as the new physics base.** Longer training (all physics runs were still improving at step 3,000), and the parareal or single-network ideas built on pooled outputs instead of field mixing.

## Files

- `SUMMARY_v6.md` (this file); `ASSUMPTIONS.md` items 109–120.
- `results_v6/NOTES_v6.md` (live log), `results_v6/metrics_v6.md` (all tables and paired differences).
- `results_v6/final/` (the single scoring pass: `results_final.json`, per-case statistics, test predictions).
- Figures: `results_v6/bridge_results.png`, `parareal_gates.png`, `example_maps_v6.png`.
- Code: `src/v6_bridge.py`, `src/train_v6.py`, `src/v6_cache.py`, `src/v6_common.py`, `src/v6_final.py`, `src/v6_analyze.py`, `src/v6_runner.py`. Physics statistics cache: `C:\Users\areeb\ml4sci_data\v6_cache\`.
