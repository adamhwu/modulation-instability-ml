"""v15 synthetic bank for the inverse tasks (2-seed): bridge predictions at random seeds + an OUT-OF-FOLD residual bank.

    python src/v15_syn.py --budget R6k --chunks 0 1        (GPU queue job, short)
Base = the rung's bridge (BR heads on clean physics) at the v14 random seed settings (physics caches syn<c>, fitted on
the first 2,989 cases of the rung only).  Residual bank = measured - cross-fitted bridge (BRcv folds) on the rung's
cases, spectrum and map residual taken from the SAME case; out-of-fold, so no inflation factor is needed (v14 used
in-sample residuals x 1.32 / 1.22).  Output: CA15/synbank_<budget>.npz in the v15_tasks.load_syn format.
"""
import os, sys, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v14_common as W
import v15_common as U
import v15_bridge as BR
import v15_knn as KN
from v5_common import DEV

IU = np.triu_indices(82, 1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", default="R6k"); ap.add_argument("--chunks", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--runs", nargs="+", default=["W_s0", "L1_s0"]); ap.add_argument("--base", default="BR"); ap.add_argument("--cv", default="BRcv")
    a = ap.parse_args()
    E = U.Exp(2)
    seeds, bs, bm = [], [], []
    for c in a.chunks:
        s_by = {}
        for run in a.runs:
            z = W.load_phys(run, f"syn{c}")
            s_by[run] = dict(seeds=torch.as_tensor(z["seeds"], dtype=torch.float32, device=DEV), sphys=torch.as_tensor(z["spec"].astype(np.float32), device=DEV),
                             mphys=torch.as_tensor(z["map"], device=DEV))
            sd = z["seeds"]
        ps, pm = BR.predict(E, a.base, a.budget, a.runs, list(range(8)), s_by_run=s_by)
        seeds.append(sd); bs.append(ps.astype(np.float32)); bm.append(pm[:, IU[0], IU[1]].astype(np.float16))
        del s_by; torch.cuda.empty_cache()
    _, rs, rm, info = KN.oof_bank(E, dict(exp=2, budget=a.budget, cv=a.cv, runs=a.runs, cv_heads=[0], nfold=4))
    rmu = rm.view(-1, 82, 82)[:, IU[0], IU[1]].cpu().numpy().astype(np.float16)
    out = os.path.join(U.CA15, f"synbank_{a.budget}.npz")
    np.savez(out + ".tmp.npz", seeds=np.concatenate(seeds), spec=np.concatenate(bs), umap=np.concatenate(bm), rspec=rs.cpu().numpy(), rmap=rmu, infl_s=1.0, infl_m=1.0)
    os.replace(out + ".tmp.npz", out)
    print("syn bank", out, len(np.concatenate(seeds)), "settings;", rs.shape[0], "residuals;", info, flush=True)
