"""v12 R1 summary: negative control, positive-control recovery, permutation null (writes results_v12/r1_controls.json)."""
import os, sys, json, glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L
import v5_common as C

U = {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(L.OUT, "r1_*.json"))}
MODELS = ("knn", "gbt", "mlp", "knn+gbt", "knn+mlp")
out = dict(neg={}, orig={}, pos={}, perm={})
print("held-out spectrum R2 (blocked / random)")
for ds in ("orig", "neg"):
    for g in ("G1", "G2", "G3", "G4"):
        row = {}
        for m in MODELS:
            for sc in ("blocked", "random"):
                r = U.get(f"r1_{ds}_{m}_{g}_{sc}")
                if r:
                    row[f"{m}|{sc}"] = dict(r2=r["spec"]["r2"], lo=r["spec"]["r2_fold_min"], hi=r["spec"]["r2_fold_max"])
        out[ds][g] = row
        print(f"{ds:4s} {g}: " + "  ".join(f"{k} {v['r2']:+.4f}" for k, v in row.items()))
print("\npositive controls: recovered / injected variance")
for kind, g, sc in (("pa", "G1", "blocked"), ("pc", "G2", "blocked"), ("pc", "G3", "blocked"), ("pb", "G1", "random"), ("pb", "G2", "random"), ("pb", "G2", "blocked"), ("pb", "G4", "blocked")):
    for m in MODELS:
        vals = {}
        for s in (5, 10, 20):
            a = U.get(f"r1_{kind}{s}_{m}_{g}_{sc}"); o = U.get(f"r1_orig_{m}_{g}_{sc}")
            if a and o:
                vals[s] = (a["spec"]["r2"] * a["sst_total"] - o["spec"]["r2"] * o["sst_total"]) / a["inj_var"]
        if vals:
            out["pos"][f"{kind}|{g}|{sc}|{m}"] = vals
            print(f"{kind} via {g} ({sc:7s}) {m:8s}: " + "  ".join(f"{s}% -> {v:.2f}" for s, v in vals.items()))
print("\npermutation null (20 shuffles, blocked)")
for m in MODELS:
    for g in ("G1", "G2", "G3", "G4"):
        v = [U[k]["spec"]["r2"] for k in U if k.startswith("r1_perm") and k.endswith(f"_{m}_{g}_blocked")]
        if v:
            out["perm"][f"{m}|{g}"] = dict(n=len(v), mean=float(np.mean(v)), p2_5=float(np.percentile(v, 2.5)), p97_5=float(np.percentile(v, 97.5)), max=float(np.max(v)))
            print(f"{m:8s} {g}: n {len(v)}, mean {np.mean(v):+.4f}, 95% [{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}], max {np.max(v):+.4f}")
C.jdump(out, os.path.join(L.V12, "r1_controls.json"))
