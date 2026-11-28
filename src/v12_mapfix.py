"""v12 fix (13:12): map R^2 of the k-NN-based units with the k-NN stage on the FULL map residual instead of its 20
principal-component scores (a check showed the 20 components cap the map R^2: L1 seeds-only 0.042 -> 0.115).

    python src/v12_mapfix.py        (idempotent; adds 'map_fullknn' to every r2_*.json of knn / knn+gbt / knn+mlp)
k-NN:     map prediction = mean of the k neighbours' full map residuals (k per fold as chosen in the unit).
stacked:  map prediction = k-NN full-map stage 1 + B (q - B^T stage 1), q = the unit's predicted scores (stage 1 +
          stage 2), i.e. the stage-2 correction acts inside the 20-component subspace, the stage-1 estimate everywhere.
Exact re-use of the units' folds and k; nothing is refitted.
"""
import os, sys, json, glob
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L


def main():
    files = sorted(glob.glob(os.path.join(L.OUT, "r2_*.json")))
    todo = {}
    for f in files:
        r = json.load(open(f, encoding="utf-8"))
        if r["model"] in ("knn", "knn+gbt", "knn+mlp") and "map" in r and "map_fullknn" not in r:
            todo.setdefault(r["base"], []).append((f, r))
        elif "map_fullknn" in r and "map_pc20" not in r:
            swap(r); json.dump(r, open(f, "w", encoding="utf-8"), indent=1)
    for b, items in todo.items():
        D = L.Data(b); Y = D.Rm.astype(np.float32)
        for f, r in items:
            g, sc, m = r["group"], r["scheme"], r["model"]
            fl = L.folds(D.R, sc)
            F = L.knn_feats(D, g if m == "knn" else "G1")
            ks = r["info"]["k"] if m == "knn" else r["info"]["k_stage1"]
            q = np.load(os.path.join(L.OUT, f"pred_{os.path.basename(f)[:-5]}.npz"))["mapq"].astype(np.float64)
            P = np.zeros_like(Y)
            for (tr, te, _, _), k in zip(fl, ks):
                t = cKDTree(F[tr]); _, nb = t.query(F[te], k); nb = nb.reshape(len(te), -1)
                s1 = Y[tr][nb].mean(1).astype(np.float64)
                if m == "knn":
                    P[te] = s1
                else:
                    P[te] = s1 + (q[te] - s1 @ D.Bm) @ D.Bm.T
            r["map_fullknn"] = L.r2_eval(Y, P, fl, L.map_blocks())
            print(f"{os.path.basename(f)}: map R2 {r['map']['r2']:+.4f} (20 comp.) -> {r['map_fullknn']['r2']:+.4f} (full-map k-NN stage)", flush=True)
            swap(r)
            json.dump(r, open(f, "w", encoding="utf-8"), indent=1)
        del D, Y


def swap(r):
    """The full-map version becomes the unit's map result; the 20-component one is kept as map_pc20."""
    r["map_pc20"] = r["map"]
    r["map"] = dict(r["map_fullknn"], r2_subspace=r["map_pc20"].get("r2_subspace"), representation="full-map k-NN stage")


if __name__ == "__main__":
    main()
