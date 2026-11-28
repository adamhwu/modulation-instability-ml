"""v12 check: is the map R^2 capped by the 20-component representation?  k-NN (seed space, G1) averaging the
neighbours' FULL 3,003-element map residuals, blocked and random folds, k chosen on the inner split.

    python src/v12_mapfull.py     -> results_v12/r2/mapfull_<base>.json
"""
import os, sys, json
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L

KS = (10, 20, 40, 80, 160, 320, 640)


def main():
    for b in ("L1", "S3", "LLT"):
        D = L.Data(b); F = L.knn_feats(D, "G1"); Y = D.Rm.astype(np.float32)
        out = {}
        for sc in ("blocked", "random"):
            fl = L.folds(D.R, sc)
            P = np.zeros_like(Y); ks = []
            for tr, te, va, itr in fl:
                t = cKDTree(F[itr]); _, nb = t.query(F[va], max(KS))
                best = min(KS, key=lambda k: float(((Y[itr][nb[:, :k]].mean(1) - Y[va]) ** 2).sum()))
                ks.append(best)
                t = cKDTree(F[tr]); _, nb = t.query(F[te], best); nb = nb.reshape(len(te), -1)
                P[te] = Y[tr][nb].mean(1)
            r = L.r2_eval(Y, P, fl, L.map_blocks()); r["k"] = ks
            out[sc] = r
            print(f"[{b}] full-map k-NN G1 {sc}: R2 {r['r2']:+.4f} [{r['r2_fold_min']:+.3f}, {r['r2_fold_max']:+.3f}] k {ks}", flush=True)
        L.save_json(out, f"mapfull_{b}.json")
        del D, Y, P


if __name__ == "__main__":
    main()
