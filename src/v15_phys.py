"""v15: clean 2-seed physics statistics (v14 clean physics, drift at the training average, 1,024 shots) on the v15 sets.

    python src/v15_phys.py real R6kx val                 (GPU queue job; inputs only, no labels)
    python src/v15_phys.py syn <chunk> <n>               (random seed settings, v14 sampler, new chunk ids >= 10)
Caches go to the v14 cache folder as clean_<run>_v15_<split>.npz (v14's train / P3k / band caches are reused as they are).
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v14_common as W
import v14_phys as P14
import v15_common as U

NB = dict(R6kx=51000, val=52000, R12kx=53000, R28kx=56000)
RUNS = ("L1_s0", "W_s0")


def load(run, split):
    """Clean physics of a v15 split (R6k = v14 train + R6kx)."""
    if split == "R6k":
        a, b = W.load_phys(run, "train"), W.load_phys(run, "v15_R6kx")
        return {k: np.concatenate([a[k], b[k]]) for k in ("spec", "map", "seeds", "idx")}
    if split in ("P3k", "band", "train"):
        return W.load_phys(run, split)
    return W.load_phys(run, "v15_" + split)


def main():
    mode = sys.argv[1]
    E = U.Exp(2); D = E.D
    sd_all = np.asarray(D.ds.raw["seeds"], dtype=np.float64)
    runs = RUNS
    for run in runs:
        model, _ = W.clean_physics(run, D)
        if mode == "real":
            for split in sys.argv[2:]:
                idx = np.asarray(E.idx[split])
                P14.run_one(model, run, "v15_" + split, sd_all[idx], idx, NB[split])
        else:
            c, n = int(sys.argv[2]), int(sys.argv[3])
            seeds = W.syn_seeds(n, 1400 + c, D.K["lam_min"], D.K["lam_max"])
            P14.run_one(model, run, f"syn{c}", seeds, -np.ones(n, dtype=np.int64), 60000 + 3000 * c)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
