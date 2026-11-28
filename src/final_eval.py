"""v2 final evaluation: the ONLY place the test split is read.

Run once, after all v2 training has finished:
    MI_RES=results_v2 python src/final_eval.py
For every finished v2 run (results_v2/<name>/final.json) it scores the selected (best-val)
state on the 200 test cases (1024 shots, seed 2025 for physics models) and writes
results_v2/test_results.json.  It refuses to run twice unless --force is given.
"""
import os, sys, json, time
import numpy as np
import torch

os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset
from train import evaluate, RES, DEV
from baselines import MLP, feats


def main(force=False):
    out_path = os.path.join(RES, "test_results.json")
    if os.path.exists(out_path) and not force:
        print("test_results.json exists; final evaluation already done (use --force to redo)")
        return
    ds = Dataset()
    te = ds.torch_split("test", DEV)
    res = {}
    names = sorted(n for n in os.listdir(RES) if os.path.exists(os.path.join(RES, n, "final.json")))
    for name in names:
        fin = json.load(open(os.path.join(RES, name, "final.json")))
        t0 = time.time()
        if fin.get("variant") == "mlp":
            ck = torch.load(os.path.join(RES, "checkpoints", f"{name}_mlp.pt"), map_location=DEV, weights_only=False)
            X = feats(te["seeds"], ck["mu"].to(DEV), ck["sd"].to(DEV))
            r = {}
            for kind in ("spec", "map"):
                n_out = 82 if kind == "spec" else 82 * 82
                net = MLP(n_out).to(DEV)
                net.load_state_dict(ck["nets"][kind]); net.eval()
                with torch.no_grad():
                    y = net(X)
                    p = torch.nn.functional.softplus(y) if kind == "spec" else \
                        0.5 * (torch.sigmoid(y.view(-1, 82, 82)) + torch.sigmoid(y.view(-1, 82, 82)).transpose(1, 2))
                r[kind] = torch.sqrt(((p - te[kind]) ** 2).mean()).item()
            res[name] = dict(test_spec_rmse=r["spec"], test_map_rmse=r["map"])
        else:
            cfgd = json.load(open(os.path.join(RES, name, "config.json")))
            m = MIModel(PhysConfig(**cfgd["cfg"]), ds.wl, cfgd["variant"], DEV)
            best = torch.load(os.path.join(RES, "checkpoints", f"{name}_best.pt"), map_location=DEV, weights_only=False)
            m.load_state_dict(best["model"])
            ft = evaluate(m, te, n_shots=1024, seed=2025)
            res[name] = dict(test_spec_rmse=ft["spec_rmse"], test_map_rmse=ft["map_rmse"],
                             test_per_case_spec=ft["spec_rmse_per_case"], test_per_case_map=ft["map_rmse_per_case"])
        res[name].update(val_spec_rmse=fin["val_spec_rmse"], val_map_rmse=fin["val_map_rmse"])
        print(f"[{name}] TEST spec {res[name]['test_spec_rmse']:.4f} map {res[name]['test_map_rmse']:.4f} "
              f"(val {fin['val_spec_rmse']:.4f}/{fin['val_map_rmse']:.4f}) {time.time()-t0:.0f}s", flush=True)
    res["_meta"] = dict(evaluated_at=time.strftime("%Y-%m-%d %H:%M:%S"), n_test=int(te["seeds"].shape[0]))
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
