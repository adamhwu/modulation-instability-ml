"""v15: bridge-corrected synthetic bank with a shared acquisition state (tasks 3-6).

    python src/v15_synbr.py --exp 2 --src s2a --out s2b --budget R6k --tag BR --run L1_s0 --heads 0 1 2 3 4 5 6 7
Input : CA15/synstate_<src>.npz  (v15_synstate.py: physics run with ONE acquisition state per case, applied to every
        shot, so spectrum and map share it).
Step  : the rung's bridge heads (fitted on real data of the rung only, on the same physics run) correct the physics
        outputs, exactly as they do for real cases:  spectrum + residual(seeds),  map = normalise(diag(a) R diag(a) + LL^T).
        The correction depends on the seeds (and on the physics map), so the shared state of a case is preserved.
Output: CA15/synbank_<out>.npz with spec, umap (float16), seeds: the format v15_tasks.py --syn reads (no residual bank:
        the case-to-case spread comes from the acquisition state inside the physics).
"""
import os, sys, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v15_common as U
import v15_bridge as BR
from v5_common import DEV

IU = np.triu_indices(82, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--budget", default="R6k"); ap.add_argument("--tag", default="BR"); ap.add_argument("--run", default="L1_s0")
    ap.add_argument("--heads", type=int, nargs="+", default=list(range(8)))
    a = ap.parse_args()
    E = U.Exp(a.exp)
    z = np.load(os.path.join(U.CA15, f"synstate_{a.src}.npz")); n = len(z["spec"])
    S_, M_ = [], []
    for i in range(0, n, 2000):
        u = z["umap"][i:i + 2000].astype(np.float32); m = np.zeros((len(u), 82, 82), dtype=np.float32)
        m[:, IU[0], IU[1]] = u; m = m + m.transpose(0, 2, 1); m[:, np.arange(82), np.arange(82)] = 1.0
        s = dict(seeds=torch.as_tensor(z["seeds"][i:i + 2000].astype(np.float32), device=DEV), sphys=torch.as_tensor(z["spec"][i:i + 2000].astype(np.float32), device=DEV),
                 mphys=torch.as_tensor(m, device=DEV))
        ps, pm = BR.predict(E, a.tag, a.budget, [a.run], a.heads, s_by_run={a.run: s})
        S_.append(ps.astype(np.float32)); M_.append(pm[:, IU[0], IU[1]].astype(np.float16))
        print(f"{i + len(u)}/{n}", flush=True)
    spec = np.concatenate(S_); umap = np.concatenate(M_)
    d = float(np.sqrt(np.mean((spec - z["spec"]) ** 2))); dm = float(np.sqrt(np.mean((umap.astype(np.float32) - z["umap"].astype(np.float32)) ** 2)))
    out = os.path.join(U.CA15, f"synbank_{a.out}.npz")
    np.savez(out + ".tmp.npz", spec=spec, umap=umap, seeds=z["seeds"], state=z["state"]); os.replace(out + ".tmp.npz", out)
    U.jdump(dict(n=int(n), src=a.src, heads=a.heads, run=a.run, budget=a.budget, rms_correction_spec=d, rms_correction_map=dm), os.path.join(U.V15, f"synbank_{a.out}.json"))
    print(f"done: {n} cases; bridge correction RMS spec {d:.4f} map {dm:.4f}", flush=True)


if __name__ == "__main__":
    main()
