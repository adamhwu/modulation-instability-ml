"""v9: val table of the bridge-head configurations (seed mean and ensemble).  Writes results_v9/bridge_val.json."""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v9_common as C9

D = C.V5Data(); va = D.arrays("val_nb"); mean = D.train_mean("train")
BD = os.path.join(C9.V9, "bridge")
cfgs = {}
for f in sorted(glob.glob(os.path.join(BD, "*.json"))):
    n = os.path.basename(f)[:-5]
    cfgs.setdefault(n.rsplit("__h", 1)[0], []).append(n)
out = {}
print(f"{'configuration':34s} n | seed mean: spec   map    skill  | ensemble: spec   map    skill   aligned spec / map   pattern")
for c, heads in sorted(cfgs.items(), key=lambda kv: kv[0]):
    ms = [json.load(open(os.path.join(BD, h + ".json"), encoding="utf-8"))["val_nb"] for h in heads]
    P = [np.load(os.path.join(BD, h + "_val.npz")) for h in heads]
    e, _ = C9.metrics(np.mean([p["spec"] for p in P], 0), np.mean([p["map"] for p in P], 0), va, mean)
    out[c] = dict(heads=heads, seed_mean={k: float(np.mean([m[k] for m in ms])) for k in ("spec_rmse", "map_rmse", "map_skill", "al_spec_rmse", "al_map_rmse", "pattern_corr")}, ensemble=e)
    s = out[c]["seed_mean"]
    print(f"{c:34s} {len(heads)} |            {s['spec_rmse']:.4f} {s['map_rmse']:.4f} {s['map_skill']:+.3f} |           {e['spec_rmse']:.4f} {e['map_rmse']:.4f} {e['map_skill']:+.3f}   {e['al_spec_rmse']:.4f} / {e['al_map_rmse']:.4f}   {e['pattern_corr']:.3f}")
C.jdump(out, os.path.join(C9.V9, "bridge_val.json"))
