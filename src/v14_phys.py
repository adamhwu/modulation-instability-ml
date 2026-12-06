"""v14: clean physics statistics (drift held at the training average; v14_common.clean_physics), 1,024 shots.

    python src/v14_phys.py real train val_nb             (GPU queue job; inputs only, no labels)
    python src/v14_phys.py syn 0 6000                     (synthetic chunk 0: 6,000 random seed settings)
Every group of B cases gets its own noise bank (seed base + group), so Monte Carlo errors are independent per case.
Output: CA14/clean_<run>_<split>.npz with spec (n,82) float32, map (n,82,82) float16, seeds (n,4), idx.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_common as C6
import v13_common as V
import v14_common as W
from v5_common import DEV

RUNS = ("L1_s0", "W_s0")
NB = dict(train=31000, val_nb=32000, P3k=33000, band=34000)


@torch.no_grad()
def run_one(model, run, split, seeds, idx, nbase, B=8):
    p = W.phys_path(run, split)
    if os.path.exists(p):
        print(run, split, "exists", flush=True); return
    perm = np.random.default_rng(1419).permutation(len(seeds))
    sd = torch.tensor(seeds[perm], dtype=torch.float32, device=DEV)
    ix = torch.zeros(len(seeds), dtype=torch.float32, device=DEV)            # ignored: index splines are held constant
    S_, M_ = [], []; t0 = time.time()
    for g in range(0, len(seeds), B):
        bank = model.draw_bank(C6.SHOTS, torch.Generator().manual_seed(nbase + g // B))
        o = model(sd[g:g + B], ix[g:g + B], bank, use_ckpt=False)
        S_.append(o["spec"].float().cpu().numpy()); M_.append(o["map"].float().cpu().numpy().astype(np.float16))
        if (g // B) % 100 == 0:
            print(f"[{run} {split}] {g}/{len(seeds)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    inv = np.argsort(perm)
    tmp = p + ".tmp.npz"
    np.savez(tmp, spec=np.concatenate(S_)[inv].astype(np.float32), map=np.concatenate(M_)[inv], seeds=seeds, idx=idx); os.replace(tmp, p)
    print(f"[{run} {split}] {len(seeds)} cases in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    mode = sys.argv[1]
    D = V.get_data()
    sd_all = np.asarray(D.ds.raw["seeds"], dtype=np.float64)
    for run in RUNS:
        model, _ = W.clean_physics(run, D)
        if mode == "real":
            for split in sys.argv[2:]:
                idx = np.asarray(D.idx[split])
                run_one(model, run, split, sd_all[idx], idx, NB[split])
        else:
            c, n = int(sys.argv[2]), int(sys.argv[3])
            seeds = W.syn_seeds(n, 1400 + c, D.K["lam_min"], D.K["lam_max"])
            run_one(model, run, f"syn{c}", seeds, -np.ones(n, dtype=np.int64), 40000 + 1000 * c)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
