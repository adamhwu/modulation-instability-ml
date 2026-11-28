# Design notes from the user: DEL across several layers (logged 2026-11-10 19:20, during the v4 run)

Your idea, as you described it:
- **DEL across k → k+2 (or k+3) as "integrating out the in-between".** An action defined only on the layers that are kept, which already accounts for every path between them. Every layer holds the whole field, so this is really about sub-grid behaviour:
  - in z: dynamics finer than the step;
  - in frequency: for example, unmeasured short-wavelength light shaping the measured bins through four-wave mixing.
- **Deterministic version: the exact discrete Lagrangian over a longer step.** L_d^(2)(A_k, A_k+2) is the action of the true path between those endpoints, an effective action obtained by coarse-graining. Precedents:
  - Offen & Ober-Blöbaum learned a discrete Lagrangian on a mesh twice as coarse;
  - Häger & Pfister needed far fewer split steps once the filters were learned.
- **Stochastic version: "scaled accordingly".** For a double step the effective noise is Σ_eff = J Σ Jᵀ + Σ: the dynamics amplify the first half's noise before the second half adds its own. Since λ ∝ 1/noise, coarse steps should get a smaller, physics-shaped λ.
- **Surprise principle.** Spend computation where the path is surprising and skip it where it is predictable. Measure surprise by step doubling: one big step against two small ones. This is essentially the coarse step's DEL residual. The MDL view: add a layer only if it reduces the residual surprise bits by more than it costs. Low-entropy, predictable stretches need fewer layers.
- **It should probably be its own model:** it has to handle a → a+1, a → a+2 and a → a+3.
- **A clean experiment, "how coarse can you go":** use the 154-layer model as teacher, then train 77-, 39- and 20-layer models, each with a learned effective discrete Lagrangian. Compare accuracy, chaos score and gradient stability.

How v4 uses this:
- **P0b** computes both surprise measures along z: step doubling at (k, k+2), and DEL residuals at spacings 1, 2 and 4. I report how well they agree.
- **P4** sets 77-layer spacing from the step-doubling surprise (Δz ∝ surprise^−0.5), plus a learnable spacing. If time allows: a 39-layer version.
- **P5** is the multi-scale DEL with λ_s = 0.1/s from the brief. If time allows, a physics-shaped weighting: λ_s ∝ 1/(measured residual variance at spacing s), the inverse-noise idea above.
- **P0b entropy finding:** the NLSE is Hamiltonian, so linearised fluctuations conserve phase-space volume (Liouville). In-band entropy growth therefore measures non-Hamiltonian parts (learned branches, free-filter gain/loss) plus non-Gaussian mixing. P0b compares the trained model with branches off and with nominal physics.

## Second note from the user (19:27)

> "Skipping a layer isn't the identity. In physics, the light still has to travel that distance, so a 'skipped' layer means merging two steps into one coarse step with a learned effective Lagrangian. Predictable doesn't always mean coarse-friendly. Early on, the strong pump makes the Kerr effect fast. It's very predictable but still needs small steps, unless the coarse step is learned. Dispersion alone is exact at any step size, so the limit comes from how dispersion and Kerr interact."

How v4 accounts for it:
- **P4 never drops a layer.** A coarse layer covers the full distance: dispersion over its whole Δz (exact at any step), Kerr phase over its whole Δz, and the merged learned corrections of the fine layers it covers (free filters and branch log-factors, overlap-weighted). Its parameters keep training, so it is a learned coarse step.
- **The spacing criterion is the step-doubling difference**, i.e. the dispersion-Kerr splitting (commutator) error. It is large where the pump is strong, early in the fibre, even though the dynamics there are very predictable. P0b's entropy profile is not used for spacing, because low entropy ≠ coarse-friendly. Entropy is used only for the P6 branching schedule, as the brief says.
- **SUMMARY_v4 will report** whether the step-doubling profile peaks early (strong Kerr) and how that compares with the entropy profile (which grows late).
