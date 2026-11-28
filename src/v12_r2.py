"""v12 R2: predictability of the base models' residuals by feature group, residual model and validation scheme.

    python src/v12_r2.py --base L1 --models mlp,knn                  (GPU queue job)
    python src/v12_r2.py --base L1 --models gbt --threads 12         (CPU process)
Spectrum and map residuals; groups G1-G5 (cumulative, see v12_lib); random and blocked 5-fold.  One JSON per unit
(results_v12/r2/r2_<base>_<model>_<group>_<scheme>.json) plus the held-out predictions (pred_<same>.npz).
GBT on G3 / G4 / G5 (blocked) also records permutation importance of feature subgroups.
"""
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L


def subgroups(names, group):
    pick = lambda f: [i for i, n in enumerate(names) if f(n)]
    sg = dict(seeds=pick(lambda n: n in ("l1", "l2", "dl", "c1", "s1", "c2", "s2", "cd", "sd", "cs", "ss")), index=pick(lambda n: n == "index"))
    if group in ("G3", "G4", "G5", "G4w"):
        sg.update(prev_seeds=pick(lambda n: n.startswith("p") and "_" in n), jumps=pick(lambda n: n.startswith("j") and "_" in n),
                  jump_into_case=pick(lambda n: n.startswith("j1_")), cycle_phase=pick(lambda n: n.startswith("cyc")))
    if group in ("G4", "G5", "G4w"):
        sg.update(prev_spec_resid=pick(lambda n: n.startswith("r") and "_spc" in n), prev_offset_gain=pick(lambda n: n.startswith("r") and (n.endswith("_off") or n.endswith("_gain"))),
                  prev_map_resid=pick(lambda n: n.startswith("r") and "_mpc" in n), prev_resid_lag1=pick(lambda n: n.startswith("r1_")),
                  prev_resid_lag2to5=pick(lambda n: n[:2] in ("r2", "r3", "r4", "r5") and n[2] == "_"))
    if group == "G5":
        sg.update(own_measurement=pick(lambda n: n.startswith("own_")))
    if group == "G4w":
        sg.update(window_6_20=pick(lambda n: n.startswith("w6_20_")), window_21_100=pick(lambda n: n.startswith("w21_100_")))
    return {k: v for k, v in sg.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--models", default="mlp,knn"); ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--groups", default="G1,G2,G3,G4,G5"); ap.add_argument("--schemes", default="blocked,random")
    ap.add_argument("--stack-random", action="store_true")
    a = ap.parse_args()
    D = L.Data(a.base)
    print(f"[{a.base}] spectrum basis cover (10 comp) {D.spec_cover:.3f} | map basis cover (20 comp, own residuals) {D.map_cover:.3f}", flush=True)
    F = D.features()
    for sc in a.schemes.split(","):
        for g in a.groups.split(","):
            for m in a.models.split(","):
                if m == "knn" and g not in ("G1", "G2"):
                    continue
                tag = f"r2_{a.base}_{m}_{g}_{sc}"
                if L.done(tag + ".json"):
                    continue
                X, names = F[g]
                imp = subgroups(names, g) if (m in ("gbt", "knn+gbt") and sc == "blocked" and g in ("G3", "G4", "G5", "G4w")) else None
                t0 = time.time()
                if m.startswith("knn+") and sc != "blocked" and not a.stack_random:
                    continue
                res = L.run_unit(D, X, m, sc, tag=tag, Fknn=L.knn_feats(D, g) if m == "knn" else (L.knn_feats(D, "G1") if m.startswith("knn+") else None),
                                 threads=a.threads, importance=imp)
                res.update(base=a.base, group=g, n_features=int(X.shape[1]), spec_cover_gbt=D.spec_cover, map_cover=D.map_cover)
                if imp:
                    res["importance_cols"] = {k: [names[i] for i in v] for k, v in imp.items()}
                L.save_json(res, tag + ".json")
                print(f"{time.strftime('%H:%M:%S')} {tag}: spectrum R2 {res['spec']['r2']:+.4f} [{res['spec']['r2_fold_min']:+.3f}, {res['spec']['r2_fold_max']:+.3f}] | "
                      f"map R2 {res['map']['r2']:+.4f} [{res['map']['r2_fold_min']:+.3f}, {res['map']['r2_fold_max']:+.3f}] (subspace {res['map']['r2_subspace']:+.3f}) | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
