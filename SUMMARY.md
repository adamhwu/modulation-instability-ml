# Overnight test: physics-structured network for seeded MI

**Data.** Boussafa et al. 2025, Zenodo 10.5281/zenodo.15179897, experimental 2-seed file (60,000 cases). I used 300 train and 100 val cases (random, seed 1234), plus **200 held-out test cases** used only for final reporting.

**Where things are.** Code is in `src/`. Outputs are in `results/`. Every choice not fixed by the brief is in `ASSUMPTIONS.md`. The time-stamped analysis written during the run is `results/NOTES.md`.

## Bottom line
1. **Winner: Variant B (A + expanding-cone residual branch).** It has the best validation score of any model trained on 300 cases (val spectrum + map = 0.1715, against 0.1754 for the paper-style MLP and 0.1834 for "predict the training mean"). On held-out test it ties the MLP (0.1672 vs 0.1674).
   - Its advantage is entirely in the **mean spectrum**: val 0.071 vs 0.079, test 0.071 vs 0.075.
   - On **correlation maps** no physics variant beats the MLP or even the training-mean map (best physics map RMSE is 0.101 val, against 0.097 for the MLP and 0.099 for the mean).
2. **The DEL penalty works, and it works as a physics prior, not just a regulariser.** In Variant C, λ = 0.1 beat both λ = 0 and A (val sum 0.185 vs 0.191 vs 0.194). It also kept training stable: gradient norm ≈ 10, against 1e3–1e8 without the penalty. Most interesting, it made C's predictions **seed-specific**; without the penalty the free filters drift to a seed-independent "average" solution.
3. **Calibrated physics alone (Variant A) is not enough at this data size.** A is Δz-converged and well calibrated, but it predicts essentially **one correlation map for every case**, and it scores slightly *worse* than the training mean (val 0.1935 vs 0.1834).
4. **Most runs were still improving when their budget ran out.** For A, C (λ = 0.1 and 1), B + DEL, ABC and B_half, the best checkpoint is the last evaluation, so all of them would benefit from more time. B and C (λ = 0) had peaked earlier.
5. **The seed-dependent signal is real and learnable from data.** The same MLP trained on 3,000 cases scores val 0.146, and on 20,000 cases 0.123. The physics prior buys roughly the gain of a ~2–3× larger dataset on spectra, and nothing yet on maps.

## Results

All physics models are evaluated with 1024 shots; RMSE is on the globally normalised spectrum and on the Pearson map rescaled to [0, 1]. The full table is in `results/metrics.md` and `results/metrics.json`.

| model | train cases | val spectrum | val map | **val sum** | test spectrum | test map | test sum |
|---|---|---|---|---|---|---|---|
| mean predictor (reference) | 300 | 0.0846 | 0.0988 | 0.1834 | 0.0858 | 0.0939 | 0.1797 |
| nominal physics, untrained | – | 0.1333 | 0.1276 | 0.2608 | 0.1428 | 0.1232 | 0.2660 |
| 5-layer MLP (paper-style) | 300 | 0.0787 | **0.0967** | 0.1754 | 0.0748 | **0.0926** | 0.1674 |
| **A**: structured physics | 300 | 0.0873 | 0.1062 | 0.1935 | 0.0890 | 0.1022 | 0.1912 |
| **B**: A + cone (switch 1/3) | 300 | 0.0708 | 0.1007 | **0.1715** | **0.0709** | 0.0963 | **0.1672** |
| B + DEL, λ = 0.1 | 300 | **0.0696** | 0.1017 | **0.1713** | 0.0718 | 0.0975 | 0.1693 |
| **C**: free filters, λ = 0 | 300 | 0.0851 | 0.1061 | 0.1912 | 0.0877 | 0.1022 | 0.1899 |
| C, λ = 0.1 | 300 | 0.0793 | 0.1056 | 0.1849 | 0.0772 | 0.1014 | 0.1786 |
| C, λ = 1 | 300 | 0.0827 | 0.1062 | 0.1889 | 0.0806 | 0.1023 | 0.1829 |
| ABC: A+B+C, DEL 0.1 (18 min, from B) | 300 | 0.0720 | 0.1007 | 0.1727 | 0.0713 | 0.0961 | 0.1674 |
| B, switch at 1/2 (25 min) | 300 | 0.0741 | 0.1017 | 0.1758 | 0.0759 | 0.0972 | 0.1731 |
| *MLP, data-scaling reference* | *3,000* | *0.0601* | *0.0864* | *0.1465* | *0.0625* | *0.0812* | *0.1437* |
| *MLP, data-scaling reference* | *19,896* | *0.0491* | *0.0735* | *0.1226* | *0.0517* | *0.0712* | *0.1229* |

**Noise floor for the map.** The 1000-shot data maps have a sampling error of ≈0.015 RMSE. A perfect stochastic model evaluated with 1024 shots would score ≈0.021. Every model is far above both, so the map error is model error, not sampling noise.

**Seed sensitivity.** For this check I shuffled the seeds among the val cases and re-predicted. A model that uses the seeds correctly should get worse. "Spread" is each model's case-to-case standard deviation of its predictions; the data's spread is 0.084 (spectrum) and 0.098 (map). Results are in `results/posthoc.json`.

| model | val spectrum: true → shuffled seeds | predicted spectrum spread | predicted map spread |
|---|---|---|---|
| A | 0.087 → 0.088 | 0.026 | 0.016 |
| B | 0.071 → **0.106** | **0.058** | 0.025 |
| B + DEL 0.1 | 0.070 → 0.102 | 0.050 | 0.020 |
| B, switch 1/2 | 0.074 → 0.106 | 0.053 | 0.023 |
| C, λ = 0 | 0.085 → 0.087 | 0.011 | 0.014 |
| C, λ = 0.1 | 0.079 → 0.093 | 0.035 | 0.020 |
| C, λ = 1 | 0.083 → 0.091 | 0.031 | 0.019 |
| ABC | 0.072 → **0.108** | **0.063** | **0.035** (map 0.101 → 0.108) |

## What worked
- **Calibration of the shared physics.** It improved the untrained physics model from 0.261 to 0.194 val sum. The learned parameters are physically interpretable (`results/learned_params.png`, `results/*/learned_params.json`):
  - γP0 = 46.7 /km (nominal 39);
  - noise-dominated MI: input noise ≈ −24 dB of pump peak in total, with its spectral shape peaked at the pump (ASE-like); seeds at −21 dB; pump jitter at the 5% bound;
  - detector resolution 0.38 nm;
  - a gain drift that tracks the measured total-power drift over case index.
- **Δz = 2.5 m is adequate for the trained model.** Re-running A's learned parameters at 1.25 m and 0.625 m changes the predictions by less than the 1024-shot sampling noise (map 0.013 vs 0.021).
- **The B cone branch** (phase- and time-shift-equivariant, intensity-conditioned, in-band, initialised to zero). It picked up seed → spectrum structure within about 12 minutes, which neither the calibrated NLSE nor the free linear filters could.
- **The in-band DEL penalty for free layers** (C, λ = 0.1). It gave stable gradients, the best C variant, and seed-specific predictions.
- **The engineering.** float32 vs float64 maps differ by 1e-3, against 3.7e-2 sampling noise. Energy is conserved to 4e-5 (float32). DEL autograd matches the closed form to 1.5e-5. B and C reproduce A exactly at initialisation. Checkpoint/resume and the restartable orchestrator were exercised for real during the night.

## What failed, or surprised me
- **Nominal γP0 = 39 puts the model in a chaotic regime** that does not match the data, and is not Δz-converged there: the map differs by 0.24 RMSE between Δz = 2.5 m and 0.6 m.
- **A's first attempt was aborted after 30 minutes**, for two reasons:
  - An *unbounded* pump-jitter parameter went to 37% rms to smooth the mean spectrum, which drove the model deep into chaos (gradient norm up to 5e4).
  - A clipping bug let *frozen* parameters' gradients inflate the global clip norm.
  - Fixes: jitter bounded at 5%, per-tensor clipping over active parameters only, frozen parameters receive no gradient. The attempt is kept in `results/A_attempt1/`.
- **The spectrum-only first stage pushes the model toward a noise-dominated regime** (high γP0 and high noise) that washes out the seeded idlers. The later stages never fully recover seed specificity in A. A coarse probe of a seeded-dominant regime was worse, so this is a property of the model class (Gaussian pump, additive noise, Kerr only), not only of the staging.
- **Correlation maps.** No physics variant predicts case-specific map structure well. The data maps contain strong seed-dependent checkerboard blocks (`results/maps_val.png`); the models mostly reproduce the shared diagonal-band structure.
- **B overfits fast.** With ~5M branch parameters on 300 cases, val plateaued after about 18 minutes while train kept falling. I stopped B at 30 of 80 minutes and finalized it from its best-val checkpoint, which is equivalent to early stopping. The saved time went to C (full ~40 min per λ), B + DEL, ABC and B_half. Applying the DEL penalty at λ = 0.1 did not materially change B.
- **The dispersion-correction basis was a poor choice.** It uses Ω²–Ω⁴ scaled at the MI band edge, so it grows about 100× toward the grid edge. Small in-band corrections became large phase rotations in noise-only bins, which inflated the full-band DEL monitor during A's stage 3.
- **Wavelength calibration.** On all 60,000 cases, the seed-dependent spectral features line up with FWM idlers (2ω_p − ω_s) only if the DFT axis is offset by about 0.8 nm, or equivalently the pump is near 1556.4 nm. **Correction (v2, 2026-11-09):** I stated this offset with the wrong sign. In the model's convention (true wavelength = labelled + shift) the offset is **+0.8 nm**, the *same* direction as A's learned +0.53 nm, not the opposite. The v1 probe that "overrode the shift" tested −0.2 to −1.0 nm, i.e. the wrong direction. See `results_v2/NOTES_v2.md`.
- **The full-band DEL residual is 98% out-of-band, even for an exact split-step trajectory.** The leapfrog/midpoint scheme mis-handles the ~2 rad per-step dispersion phase in noise-only bins. I restricted the penalty to the ±12 nm MI band.

## Which variant won
**B (switch at 1/3), or equivalently B + DEL, or ABC; the three are within noise of each other.** It is best on val and ties the MLP on test, and it is the only family with strong, correct seed sensitivity. Among the "stay-physical" variants, **C with λ = 0.1** is best: it beats A on both val and test and is the most interpretable model that improves on A. **The short ABC run is the most promising direction.** It matches B's accuracy (test 0.1674 vs 0.1672) and gives the best physics test map (0.0961). It does that while sitting about 5× closer to NLSE dynamics in-band (relative DEL residual 0.08 vs 0.37 for B), and it is the most seed-specific model on maps.

## Next steps (in the order I would do them)
1. **Pin down the wavelength calibration.** Either initialise the detector shift at +0.8 nm (sign corrected in v2) or make the pump wavelength learnable, and check which one is right against the experimental setup. This is the cheapest likely win for seed → idler placement.
2. **Train spectrum and map jointly from the start**, or drop the spectrum-only stage. Alternatively, keep the noise level bounded during stage 0 so the model cannot buy spectral smoothness with chaos.
3. **Regularise the B branch.** Share weights across layers, or add weight decay or an L2 on branch outputs. Use a stronger DEL λ for B (B's in-band residual was ~0.04, so λ ≈ 1–3 would actually bite).
4. **Taper the dispersion correction outside the MI band**, or use a band-limited spline basis in Ω, so the full-band DEL monitor stays meaningful.
5. **Make the noise model richer for the maps.** Candidates are temporally structured pump noise (ASE with finite bandwidth), seed amplitude and phase jitter, and pump chirp. Any of these could create the seed-dependent correlation blocks.
6. **Combine:** C (λ ≈ 0.1) filters plus a regularised B branch plus the calibration fix, trained jointly. The 18-minute ABC run already ties B while being much more physical. Train it from A (not from an already-overfitted B) for ~1–2 h with λ ≈ 0.1–0.3.
7. **Scale the data.** The physics models have few parameters outside the branch and are cheap to train on more cases. The MLP needs ~20,000 cases to reach val 0.123; it would be informative to see where B or C land with 3,000.
8. **Speed.** The laptop runs in its "Silent" power profile, which caps the GPU at ~45 W. Balanced or performance mode should give roughly 1.5–2× more steps for the same wall-clock budget.

## Things that were skipped or shortened
- **A's budget** was 105 min rather than ~2 h, because of the 30 min restart (attempt 1).
- **B** was stopped at 30 of 80 min because of overfitting.
- **C** got ~40 min per λ, as in the brief.
- **B + DEL** got 20 min and **ABC** 18 min, both short.
- **B with switch at 1/2** ran for 25 min. It came out worse than switching at 1/3 (val 0.1758 vs 0.1715, test 0.1731 vs 0.1672) and overfits the same way, so fewer branch layers do not fix overfitting; regularisation is needed.
- Nothing in the brief was skipped. Everything ran; only budgets were adjusted as listed.

## Files
| path | contents |
|---|---|
| `results/metrics.json`, `results/metrics.md` | all metrics, noise floors, post-hoc diagnostics |
| `results/loss_curves.png` | train and val curves for every run, with stage boundaries |
| `results/maps_val.png` | predicted vs measured maps for 4 val cases |
| `results/spectra_val.png` | predicted vs measured spectra for the same 4 cases |
| `results/learned_params.png` | learned γ_eff(z), noise PSD, gain drift, dispersion corrections |
| `results/<run>/` | per run: `final.json`, `history.json`, `log.txt`, `learned_params.json`, `predictions.npz` |
| `results/checkpoints/` | resumable checkpoints (`<run>.pt`) and best-val states (`<run>_best.pt`) |
| `results/first_checks.json` | energy conservation, float32 vs float64, Δz convergence, DEL check, benchmark |
| `results/scan.json`, `results/posthoc.json` | γP0 × noise scan; Δz transfer and seed sensitivity |

## Reproduce
Use `C:\Users\areeb\AppData\Local\Python\pythoncore-3.12-64\python.exe`:
- `src/run_all.py` runs everything in priority order under the deadline in `results/plan.json`. It skips finished runs and resumes interrupted ones.
- `src/tests_first.py` runs the first checks.
- `src/posthoc.py dz:A seed:B ...` runs the post-hoc diagnostics.
- `src/analyze.py` regenerates the plots and tables.
