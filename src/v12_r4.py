"""v12 R4: does more residual data reveal more?  Blocked-CV R^2 of G1 and G3 at 2,000 / 5,000 / 10,000 / 15,000
residual-pool cases (nested random subsets, rng 1216; folds re-made inside each subset, same 200-index gap).

    python src/v12_r4.py --base L1 --models mlp          (GPU queue job)
    python src/v12_r4.py --base L1 --models gbt          (CPU process)
The 15,000 point is the R2 unit itself (copied).
"""
import os, sys, json, time, shutil, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L

SIZES = (2000, 5000, 10000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="L1"); ap.add_argument("--models", default="gbt"); ap.add_argument("--groups", default="G1,G3")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    D = L.Data(a.base)
    F = D.features(upto="G3")
    perm = np.random.default_rng(1216).permutation(len(D.R))
    for m in a.models.split(","):
        for g in a.groups.split(","):
            src = f"r2_{a.base}_{m}_{g}_blocked.json"
            if L.done(src) and not L.done(f"r4_{a.base}_{m}_{g}_15000.json"):
                shutil.copy(os.path.join(L.OUT, src), os.path.join(L.OUT, f"r4_{a.base}_{m}_{g}_15000.json"))
            for n in SIZES:
                name = f"r4_{a.base}_{m}_{g}_{n}.json"
                if L.done(name):
                    continue
                sub = np.sort(perm[:n])
                t0 = time.time()
                Fk = L.knn_feats(D, g)[sub] if m == "knn" else (L.knn_feats(D, "G1")[sub] if m.startswith("knn+") else None)
                res = L.run_unit(D, F[g][0][sub], m, "blocked", Fknn=Fk, threads=a.threads, sub=sub)
                res.update(base=a.base, group=g, n_cases=n)
                L.save_json(res, name)
                print(f"{time.strftime('%H:%M:%S')} {name}: spectrum R2 {res['spec']['r2']:+.4f} map R2 {res['map']['r2']:+.4f} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
