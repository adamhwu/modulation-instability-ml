# Four-seed experiment v1

Fresh V9-style simulator, direct feed-forward baseline, and one bridge head trained on the experimental four-seed dataset from Boussafa et al. (2025).

The shared split has 2,989 training cases, 500 validation cases, and 3,000 test cases, with split seed 1234. Predictions use the seed wavelengths and phases. The simulator uses 1,024 Monte Carlo shots per route for the final evaluation. Checkpoints are selected by validation performance.

## Reported test results

The following values were reported by HPC3 evaluation job 60286727. The downloaded `metrics.json` is the machine-readable source.

| Model | Spectrum RMSE | Map RMSE | Parameters | Measured milliseconds per case |
| --- | ---: | ---: | ---: | ---: |
| Simulator | 0.05509118 | 0.10769647 | 6,645,857 | 118.2336 |
| Direct neural network | 0.05356148 | 0.10094425 | 8,296,598 | 0.05162 |
| Simulator plus bridge | 0.05148105 | 0.09516397 | 23,518,793 | 118.2849 |

Spectrum errors use a training-derived global scale of 0.054741378873586655. Pearson correlation maps are rescaled using `(r + 1) / 2`. RMSE pools squared errors across cases and output elements. Inference measurements use the evaluation batch sizes, and the bridge time includes the simulator pass.

The bridge reduces spectrum RMSE by approximately 3.9% and map RMSE by 5.7% relative to this direct baseline. The baseline approximates the paper's feed-forward approach. Different model sizes and training budgets remain relevant when interpreting the comparison. These are results from one training seed.

## Artifacts

- `metrics.json` records the held-out comparison.
- `physics_training.json`, `baseline_training.json`, and `bridge_training.json` record settings, validation histories, and training resource measurements.
- `logs/` contains the downloaded Slurm output.

Source HPC3 run directory is `/data/class/mae93/adamhw/mi-four-seed/run`. Model weights and data caches use `.pt` and `.npz` files, which the repository's `.gitignore` excludes.

The experiment preparation and HPC3 commands are in `../hpc3/FOUR_SEED_PLAN.md`.

## Sources

- [Boussafa et al., Nature Communications (2025)](https://doi.org/10.1038/s41467-025-62713-x)
- [Experimental and numerical datasets](https://zenodo.org/records/15179897)
