"""v3 Stage 0: how much of the ABC map error is simulation shot noise?

    python src/v3_stage0.py [val|test]
Re-evaluates the three v2 ABC checkpoints with 256/1024/2048/4096 simulated shots and fits
map_RMSE^2 = e0^2 + c/N.  Writes results_v3/stage0_<split>.json (+ shots_vs_rmse.png for val).
"""
import os, sys, json, time
import numpy as np
import torch

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
if SPLIT == "test":
    os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset
from train import evaluate, DEV

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results_v2")
V3 = os.path.join(ROOT, "results_v3")
DATA_FLOOR = 0.016
SHOTS = [(256, 3), (1024, 2), (2048, 1), (4096, 1)]      # (shots, independent noise banks)


def fit(ns, mse):
    A = np.stack([np.ones(len(ns)), 1.0 / np.asarray(ns, float)], 1)
    sol = np.linalg.lstsq(A, np.asarray(mse), rcond=None)[0]
    e0sq, c = float(sol[0]), float(sol[1])
    return dict(e0=float(np.sqrt(max(e0sq, 0))), c=c,
                e0_noise_corrected=float(np.sqrt(max(e0sq - DATA_FLOOR ** 2, 0))))


def main():
    out_path = os.path.join(V3, f"stage0_{SPLIT}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    ds = Dataset()
    sp = ds.torch_split(SPLIT, DEV)
    for s in range(3):
        name = f"ABC_s{s}"
        if name in res and len(res[name]["rows"]) == len(SHOTS):
            continue
        cfgd = json.load(open(os.path.join(V2, name, "config.json")))
        m = MIModel(PhysConfig(**cfgd["cfg"]), ds.wl, cfgd["variant"], DEV)
        m.load_state_dict(torch.load(os.path.join(V2, "checkpoints", f"{name}_best.pt"), map_location=DEV,
                                     weights_only=False)["model"])
        rows = []
        for n, reps in SHOTS:
            t0 = time.time()
            rs = [evaluate(m, sp, n_shots=n, seed=5000 + 17 * r + n, B=4 if n > 1024 else 8) for r in range(reps)]
            rows.append(dict(shots=n, reps=reps,
                             map_mse=float(np.mean([r["map_rmse"] ** 2 for r in rs])),
                             spec_mse=float(np.mean([r["spec_rmse"] ** 2 for r in rs])),
                             map_rmse_each=[r["map_rmse"] for r in rs], spec_rmse_each=[r["spec_rmse"] for r in rs]))
            print(f"[{name}] {SPLIT} shots {n}: map {np.sqrt(rows[-1]['map_mse']):.4f} spec "
                  f"{np.sqrt(rows[-1]['spec_mse']):.4f} ({time.time()-t0:.0f}s)", flush=True)
        ns = [r["shots"] for r in rows]
        res[name] = dict(rows=rows, map_fit=fit(ns, [r["map_mse"] for r in rows]),
                         spec_fit=fit(ns, [r["spec_mse"] for r in rows]))
        print(f"[{name}] map fit {res[name]['map_fit']}  spec fit {res[name]['spec_fit']}", flush=True)
        json.dump(res, open(out_path, "w"), indent=1)
        del m; torch.cuda.empty_cache()
    names = [f"ABC_s{s}" for s in range(3)]
    e0 = [res[n]["map_fit"]["e0"] for n in names]; ec = [res[n]["map_fit"]["e0_noise_corrected"] for n in names]
    s0 = [res[n]["spec_fit"]["e0"] for n in names]
    res["_summary"] = dict(map_e0_mean=float(np.mean(e0)), map_e0_std=float(np.std(e0, ddof=1)),
                           map_e0_noise_corrected_mean=float(np.mean(ec)), spec_e0_mean=float(np.mean(s0)),
                           spec_e0_std=float(np.std(s0, ddof=1)), data_floor=DATA_FLOOR,
                           map_rmse_by_shots={str(n): float(np.mean([np.sqrt(res[k]["rows"][i]["map_mse"]) for k in names]))
                                              for i, (n, _) in enumerate(SHOTS)},
                           spec_rmse_by_shots={str(n): float(np.mean([np.sqrt(res[k]["rows"][i]["spec_mse"]) for k in names]))
                                               for i, (n, _) in enumerate(SHOTS)})
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res["_summary"], indent=1))
    if SPLIT == "val":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        mlp = np.mean([json.load(open(os.path.join(V2, f"mlp_s{s}", "final.json")))["val_map_rmse"] for s in range(3)])
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        xx = np.logspace(np.log10(200), np.log10(20000), 100)
        for i, n in enumerate(names):
            r = res[n]
            ax.plot([q["shots"] for q in r["rows"]], [np.sqrt(q["map_mse"]) for q in r["rows"]], "o", c="#009e73",
                    label="ABC (3 seeds), measured" if i == 0 else None)
            f = r["map_fit"]
            ax.plot(xx, np.sqrt(f["e0"] ** 2 + f["c"] / xx), c="#009e73", lw=1, alpha=0.7,
                    label="fit  e0² + c/N" if i == 0 else None)
        ax.axhline(res["_summary"]["map_e0_mean"], c="#009e73", ls=":", lw=1.2)
        ax.text(210, res["_summary"]["map_e0_mean"] - 0.0007, f"ABC, infinite shots: {res['_summary']['map_e0_mean']:.4f}",
                fontsize=8, color="#00705a", va="top")
        ax.axhline(mlp, c="#e69f00", lw=1.5)
        ax.text(210, mlp - 0.0007, f"MLP (300 cases): {mlp:.4f}", fontsize=8, color="#a87400", va="top")
        ax.set_xscale("log"); ax.set_xlabel("simulated shots N"); ax.set_ylabel("val map RMSE")
        ax.set_title("ABC map error vs number of simulated shots")
        ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(V3, "shots_vs_rmse.png"), dpi=110)


if __name__ == "__main__":
    main()
