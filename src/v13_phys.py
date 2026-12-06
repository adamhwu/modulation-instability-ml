"""v13 S0: physics statistics of W_s0 and L1_s0 (1,024 shots) on the P3k set, as v6-style caches (split 'v13P').
Inputs only (seeds, case index), no labels.  Every group of 8 cases gets its own noise bank (seed 7000 + group,
cases shuffled with rng 1319), so Monte Carlo errors are independent per case (as v12 did for the pool).

    python src/v13_phys.py        (GPU queue job)
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_common as C6
import v9_common as C9
import v13_common as V
from v5_common import DEV


@torch.no_grad()
def phys(run, D, R, split):
    p = C9.cpath(run, split)
    if os.path.exists(p):
        print(run, split, "exists"); return
    model, _ = C9.load_run(run, D)
    perm = np.random.default_rng(1319).permutation(len(R))
    sd = torch.tensor(D.ds.raw["seeds"][R[perm]], dtype=torch.float32, device=DEV); ix = torch.tensor(R[perm], dtype=torch.float32, device=DEV)
    S_, M_ = [], []
    t0 = time.time()
    for g in range(0, len(R), 8):
        bank = model.draw_bank(C6.SHOTS, torch.Generator().manual_seed(7000 + g // 8))
        o = model(sd[g:g + 8], ix[g:g + 8], bank, use_ckpt=False)
        S_.append(o["spec"].float().cpu().numpy()); M_.append(o["map"].float().cpu().numpy().astype(np.float16))
        if (g // 8) % 100 == 0:
            print(f"[{run}] {g}/{len(R)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    inv = np.argsort(perm)
    tmp = p + ".tmp.npz"
    np.savez(tmp, spec=np.concatenate(S_)[inv].astype(np.float32), map=np.concatenate(M_)[inv].astype(np.float32), idx=R); os.replace(tmp, p)
    print(f"[{run}] {split} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    del model; torch.cuda.empty_cache()


def main():
    D = V.get_data()
    for run in ("L1_s0", "W_s0"):
        phys(run, D, D.idx["P3k"], "v13P")


if __name__ == "__main__":
    main()
