# Running analysis notes (written during the run)

## 23:00–23:25: before training
- **Regime mismatch with the nominal γP0.** With γP0 = 39, noise at −60 dB and seeds at −25 dB, the small-signal MI gain is about 70 dB. The simulated dynamics become chaotic, with peak power up to about 6× P0 and spectra spanning 1541–1570 nm. The data spectrum is much narrower: an SPM-broadened pump at about 1556.1–1558.5 nm plus idler and MI lobes out to about 1562 nm. A coarse scan puts the spectrum optimum at γP0 ≈ 16–22 /km.
- **Δz = 2.5 m is only valid in the calibrated regime.** At γP0 = 39 the map at Δz = 2.5 m differs from the Δz = 0.6 m map by 0.24 RMSE, far above sampling noise. At γP0 ≤ 25 the difference is below 0.005. This has to be re-checked at the trained γP0.
- **Seeds are blue of the pump, the detector is red.** Every seed lies at 1551.3–1556.3 nm and the detector covers 1556.07–1565.96 nm, so the data shows only idlers, MI, and the red half of the SPM pump. The seed-dependent signal is indirect.
- **A trivial predictor is hard to beat.** Predicting the training-set mean gives val 0.0846 / 0.0988 (spectrum / map). Ridge on seed features gives 0.078 / 0.098. The 5-layer MLP on 300 cases gives 0.0787 / 0.0967. With 300 cases, almost all of what any model can capture is the shared, case-independent structure.
- **Nominal physics without training is worse than the mean predictor**: 0.133 / 0.128.
- **Map fluctuations need a stronger source.** At the γP0 values that fit the spectrum, noise-seeded MI fluctuations are far below any reasonable detector noise, so the model maps come out uncorrelated (map RMSE ≈ 0.12). Adding pump power jitter creates strong correlations, but in the wrong pattern (map RMSE gets worse). The learnable noise level, noise shape, jitter, and detector noise have to find this balance in training.
- **The GPU is power-capped.** The laptop's "Silent" power profile caps the GPU at about 45 W (software power cap), so throughput is roughly 1.5–2× lower than in balanced or performance mode. I left the setting alone.

## 23:23–23:53: Variant A, attempt 1 (aborted at 30 min; kept in `results/A_attempt1`)
- **Stage 0 (spectrum only) pushed into the chaotic regime.** γP0 went 39 → 51, noise −60 → −49 dB, and seed level −25 → −21 dB. Val spectrum RMSE fell 0.133 → 0.089, still above the mean predictor's 0.085. The DEL monitor rose 1.5e-3 → 1.2e-2 as the dynamics got stiffer.
- **The global gradient norm exploded:** 0.07 → 274 → 6e3 → 5e4.
- **Diagnosis from the step-1452 checkpoint:**
  - **Pump jitter learned 37% rms**, which is unphysical. The model used giant shot-to-shot power swings to smooth the mean spectrum and create fluctuations. Those high-power shots in a γP0 ≈ 47 regime are deeply chaotic, which produced the exploding pathwise gradients.
  - **Clipping bug:** gradients of *frozen* parameters (the dispersion correction, norm 30–50) were included in the global-norm clip, which throttled the active calibration parameters.
  - Detector noise grew to 0.06 (normalised units), which is plausible for single-shot DFT.
- **Fixes for attempt 2:** per-tensor clipping over active parameters only; frozen parameters get no gradient; pump jitter bounded to ≤5% rms via a sigmoid. A was restarted at 23:56 with a 105 min budget.
- **Lesson:** a free, unbounded stochastic "nuisance" parameter will absorb model mismatch in physically meaningless ways. In stochastic physics models, noise parameters need physical bounds.

## 00:00–00:30: Variant A, attempt 2
- **Stable training after the fixes.** The gradient norm stays in 0.07–4, against up to 5e4 in attempt 1. The model still moves strongly toward a noise-driven, highly nonlinear regime: γP0 ≈ 55, input noise ≈ −39 dB, seeds ≈ −20 dB, pump jitter pinned at the 5% bound, detector noise ≈ 0.03. The DEL monitor is ≈ 8e-3, against 1.5e-3 at nominal settings.
- **Val at 24 min: spectrum 0.092, map 0.109.** This is still worse than the mean predictor (0.085 / 0.099).
- **Data-driven calibration check on all 60,000 cases.** The seed-dependent part of the measured spectra correlates with FWM idler templates (ω_i = 2ω_p − ω_s) at 0.12 when the detector axis is shifted by **−0.85 nm** (or, near-degenerately, the pump is at ≈1556.4 nm). With no offset the correlation is 0.027. So the data's seed signal is real, and either the DFT wavelength axis or the stated pump wavelength is off by ~0.4–0.85 nm. *(v2 correction: in the model's convention, true = labelled + shift, this offset is +0.8 nm, the same direction as A's learned +0.53 nm. The probe below used the wrong sign. See results_v2/NOTES_v2.md.)*
- **But overriding the shift in A's current state does not help** (spectrum RMSE 0.089 at every shift from −0.2 to −1.0 nm). Probing seed level (−20 to −8 dB), noise level (−60 to −39 dB) and γP0 (30, 55) around A's state also gives at most 2% improvement. **Interpretation:** in the regime A converged to, noise-driven MI washes out the seeded idlers, so the model is effectively seed-independent. The data wants strong, structured fluctuations (maps) *and* clear seed-locked idlers (spectra), and a Gaussian-pump/additive-noise NLSE does not seem able to produce both at once.
- **MLP data scaling on CPU, same architecture, same val/test:** n = 300 gives 0.079 / 0.097, n = 3000 gives **0.060 / 0.086**. The seed-dependent structure is learnable from enough data. About 50% of case-to-case spectral variance is seed-explained at n = 3000.

## 01:42: Variant A final (best step 7327 of 7400, 1024 shots)
- **Val 0.0873 / 0.1062, test 0.0890 / 0.1022** (spectrum / map). It is slightly *worse* than the mean predictor (val 0.0846 / 0.0988) and the 300-case MLP (0.0787 / 0.0967), but much better than nominal physics (0.133 / 0.128).
- **Learned calibration:**

  | parameter | learned value | nominal / init |
  |---|---|---|
  | γP0 | 46.7 /km | 39 |
  | input noise | −37.4 dB | −60 |
  | seeds | −20.9 dB | −25 |
  | detector FWHM | 0.38 nm | 0.48 |
  | detector shift | +0.53 nm | 0 |
  | pump jitter | 4.8% | at the 5% bound |
  | detector noise | ≈0.017 | 0.01 |

  In short: a strongly noise-driven MI regime.
- **The A-structured corrections helped modestly.** Stage 2 (dispersion and γ splines, detector FWHM, seed-λ spline, pump drift) moved val from 0.092 / 0.109 to 0.087 / 0.106. The full-band DEL monitor jumped to 0.05–0.27 during stage 2. The likely cause is that the Ω³/Ω⁴ dispersion-correction basis is scaled at the MI band edge and grows ~100× toward the grid edge, so a small in-band correction becomes a large phase rotation in noise-only bins. **Fix for next time:** taper the dispersion correction outside the band.
- **Δz transfer: the learned model is converged.** Re-running A's learned parameters at Δz = 1.25 m and 0.625 m changes predictions by 0.0015–0.0025 (spectrum) and 0.008–0.013 (map), below the noise-only difference between two 1024-shot draws (map 0.021). In the learned regime, where jitter and noise average the chaos out, Δz = 2.5 m is adequate. The earlier non-convergence at γP0 = 39 does not carry over.
- **Seed sensitivity (seeds shuffled among val cases):**
  - **Spectrum:** predictions change by 0.036 (noise-only 0.004), so A *does* use the seeds. But val RMSE with shuffled seeds is 0.0880 vs 0.0873 with true seeds, so its seed-dependent structure is almost uncorrelated with the data's.
  - **Map:** predictions change by 0.022, the same as noise-only. **A predicts essentially one map for all cases** (case-to-case sd 0.016 vs the data's 0.098).
  - **Conclusion:** A is a well-calibrated "average-regime" model that does not capture seed → map structure.

## 01:42–02:13: Variant B (A + expanding-cone residual branch, switch at 1/3)
- **Fast gain on the spectrum, then overfitting.** Val spectrum went 0.087 → 0.071 within 12 min. Val then plateaued (0.0703–0.0713 from 18 to 30 min) while train spectrum kept falling (0.048 → 0.034). The branch has ~5M parameters against 300 training cases. Val map improved slowly, 0.107 → 0.102.
- **Stopped at 30 of 80 min** and finalized from the best-val checkpoint (step 1054, t = 24 min) with `src/finalize.py`. That is equivalent to early stopping. The 50 min saved went to C (back to 40 min per λ, as in the brief) and to B_half.
- **Final: val 0.0708 / 0.1007, test 0.0709 / 0.0963.** B is the **best spectrum model at 300 cases** (MLP 0.079 / 0.075; mean predictor 0.085 / 0.086). On the map it is still worse than the MLP (0.097 / 0.093) and the mean predictor (0.099 / 0.094).
- **Seed sensitivity: B really uses the seeds.** Shuffling seeds raises val spectrum RMSE 0.071 → 0.106 and val map 0.101 → 0.105. The predicted case-to-case spectral spread is 0.058 (data 0.084; A 0.026). The predicted map spread is 0.025 (data 0.098), so maps remain mostly case-independent, but the seed effect on them (0.037) is now above the noise-only change (0.021).
- **The full-band DEL monitor rose to 0.10–0.15** (A ended at ≈0.05–0.09). The branch pushes the in-band dynamics away from NLSE structure, as expected.
- **Takeaway:** a small learned in-band nonlinearity on top of calibrated split-step physics captures seed → spectrum structure that the calibrated NLSE alone cannot. Its capacity needs regularisation: weight decay, fewer layers (B_half tests this), or a DEL penalty (B+DEL, if triggered).

## 02:13–02:53: Variant C, λ = 0 (free per-layer log-FIR filters + per-layer Kerr scale, no DEL penalty)
- **Fast steps** (0.38 s/step at B = 4). Best val came early (t ≈ 12 min). After that the free layers drifted: val spectrum 0.0855 → 0.0878, the full-band DEL monitor rose to 1.15, and the gradient norm reached 1e5–1e8 (chaotic sensitivity; per-tensor clipping kept training finite).
- **Final (best step 1879): val 0.0851 / 0.1061, test 0.0877 / 0.1022.** Marginally better than A on val (sum 0.1912 vs 0.1935) and equal on test.
- **Seed sensitivity: C (λ = 0) is *less* seed-dependent than A.** Predicted spectral case-to-case spread is 0.011 (A 0.026, B 0.058). Shuffling seeds costs only 0.002 in val. Its gain over A is a better *average* spectrum. That fits expectations: free filters are linear and case-independent, so they cannot add seed-specific structure. The only route to seed specificity is the nonlinear dynamics, and B's intensity-dependent branch adds exactly that.

## 02:53–03:34: Variant C, λ = 0.1 (in-band DEL penalty)
- **Stable training.** The gradient norm stayed at 4–18 the whole run, against 1e3–1e8 at λ = 0. Val kept improving until the end, with the best at step 6033 of ~6300.
- **The in-band relative DEL residual grew from 1.6e-3 to ~1–2e-2** (penalty ≈ 1–2e-3, small next to the data loss of ~0.19). It was enough to keep the free layers near NLSE dynamics where the field has energy. The full-band monitor still wandered (0.09–1.7) because out-of-band bins are deliberately not penalised.
- **Final (best step 6033): val 0.0793 / 0.1056, test 0.0772 / 0.1014.** It **beats A** (val sum 0.1849 vs 0.1935) and **beats C at λ = 0** (0.1912). So the conditional "apply the penalty to A or B" is triggered.
- **Seed sensitivity: the penalty makes C seed-specific.** Shuffling seeds raises val spectrum 0.079 → 0.093. The predicted spectral case-to-case spread is 0.035, against 0.011 at λ = 0 and 0.026 for A.
- **Interpretation:** without the penalty, the free filters drift to a seed-independent "average-spectrum" solution, which is easier for gradient descent through chaotic dynamics. Holding the in-band dynamics near the NLSE preserves the physical seed → idler/FWM mechanism, and the extra filter freedom then improves both the average and the seed-specific structure. The variational penalty works here as an inductive bias, not just as a regulariser.

## 03:34–04:15: Variant C, λ = 1
- **Most physical run.** In-band DEL held at ~2.5e-3 and the full-band monitor mostly at ~1e-2 (A's level), with stable gradients (2–9). It learned more slowly than λ = 0.1.
- **Final (best step 6122): val 0.0827 / 0.1062, test 0.0806 / 0.1023.** That is val sum 0.1889: better than A (0.1935) and λ = 0 (0.1912), worse than λ = 0.1 (0.1849).
- **Seed-specific, like λ = 0.1.** Shuffled-seed val spectrum is 0.091 vs 0.083, and the predicted spectral spread is 0.031.
- **λ sweep ranking (val sum):** 0.1 (0.185) < 1 (0.189) < 0 (0.191) < A (0.194). A moderate variational penalty is best. Too strong limits the extra freedom; none lets the free layers drift to a seed-independent solution.
- **Conditional step triggered:** λ = 0.1 and λ = 1 both beat A, so the penalty is applied to B (`B_del0.1`, warm-started from A exactly like B, 20 min).

## 04:15–04:36: B + DEL (λ = 0.1), the conditional step
- Warm-started from A exactly like B, with a 20 min budget (B's best was at 24 min).
- **Final (best step 873): val 0.0696 / 0.1017, test 0.0718 / 0.0975.** B was val 0.0708 / 0.1007, test 0.0709 / 0.0963, so this is **a tie within noise**. The penalty slightly reduced overfitting (train spectrum at 18 min: 0.052 vs B's 0.048) and kept seed specificity (shuffled-seed val spectrum 0.102; predicted spread 0.050).
- The in-band DEL residual grew to ~0.04 (penalty ≈ 4e-3). That is too small, next to a data loss of ~0.17, to restrain a 5M-parameter branch. A larger λ, or an L2 penalty on the branch outputs, would be the next thing to try.

## 04:36–04:55: ABC (A + B branch + C free filters + in-band DEL, λ = 0.1), warm-started from B
- At the start the in-band DEL residual was **0.37**: B's branch had pushed the in-band dynamics far from the NLSE. The λ = 0.1 penalty pulled it down to **0.08** within 12 min. Train spectrum rose from 0.036 to 0.041, so B's memorisation was partly undone.
- **Final (best step 1311): val 0.0720 / 0.1007, test 0.0713 / 0.0961.** That ties B (val sum 0.1727 vs 0.1715; test 0.1674 vs 0.1672). It is the **best physics test map** (0.0961), alongside B's 0.0963.
- **The most seed-specific model, including on maps.** Shuffling seeds moves val spectrum 0.072 → 0.108 and val map **0.101 → 0.108**, the largest map effect of any model. The predicted map spread is 0.035 (B 0.025, A 0.016).
- **Takeaway:** the combination keeps B's accuracy while sitting ~5× closer to NLSE dynamics in-band, and it carries more seed-specific map structure. That makes it the most promising direction to pursue, with longer training and the calibration fix.

## 04:55–05:21: B with switch at 1/2 (25 min)
- **Final (best step 1364, the last evaluation): val 0.0741 / 0.1017, test 0.0759 / 0.0972.** That is worse than switching at 1/3 (val 0.0708 / 0.1007, test 0.0709 / 0.0963). It overfits the same way (train spectrum 0.049 at 18 min vs val 0.075) and is seed-specific (shuffled-seed val spectrum 0.106).
- **An earlier switch, with more branch layers, is better here.** Fewer branch layers do not fix overfitting; the fix has to be explicit regularisation.

## 05:21: pipeline finished. All brief items ran; `results/skipped.json` was not needed.
