"""v3 final evaluation: the only v3 code that reads the test split.  Run once, after training.

    python src/v3_final.py
Scores on the 200 test cases: v2 ABC (2048 shots and the infinite-shot extrapolation e0, via
v3_stage0.py test), every finished v3 model, and copies the v2 MLP test numbers (already
scored once in v2; not re-scored).  Writes results_v3/test_results.json.
"""
import os, sys, json, subprocess
import numpy as np
import torch

os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import evaluate, DEV
import train_v3 as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results_v2"); V3 = os.path.join(ROOT, "results_v3")
OUT = os.path.join(V3, "test_results.json")


def main():
    if os.path.exists(OUT) and "--force" not in sys.argv:
        print("test_results.json exists: final evaluation already done"); return
    res = {}
    subprocess.run([sys.executable, os.path.join(ROOT, "src", "v3_stage0.py"), "test"], check=True)
    s0 = json.load(open(os.path.join(V3, "stage0_test.json")))
    res["ABC_v2"] = dict(per_seed={k: dict(map_e0=v["map_fit"]["e0"], spec_e0=v["spec_fit"]["e0"],
                                           map_2048=float(np.sqrt(v["rows"][2]["map_mse"])),
                                           spec_2048=float(np.sqrt(v["rows"][2]["spec_mse"])))
                                   for k, v in s0.items() if not k.startswith("_")}, summary=s0["_summary"])
    for name in sorted(os.listdir(V3)):
        fp = os.path.join(V3, name, "final.json")
        if not os.path.exists(fp):
            continue
        cfg = json.load(open(os.path.join(V3, name, "config.json")))
        ds, m, sm, _ = T.build(cfg["mode"], cfg["k_star"], cfg["n_bins"])
        ck = torch.load(os.path.join(V3, "checkpoints", f"{name}_best.pt"), map_location=DEV, weights_only=False)
        m.load_state_dict(ck["model"])
        if ck["extra"] is not None:
            with torch.no_grad():
                sm.extra.copy_(ck["extra"].to(DEV))
        te = ds.torch_split("test", DEV)
        r = {}
        if cfg["mode"] == "mc":
            for n in (65, 2048):
                ev = evaluate(m, te, n_shots=n, seed=2025, B=4)
                r[f"test_spec_rmse_{n}"], r[f"test_map_rmse_{n}"] = ev["spec_rmse"], ev["map_rmse"]
            r["test_spec_rmse"], r["test_map_rmse"] = r["test_spec_rmse_2048"], r["test_map_rmse_2048"]
        else:
            ev = T.eval_det(sm, te)
            r["test_spec_rmse"], r["test_map_rmse"] = ev["spec_rmse"], ev["map_rmse"]
            mc = evaluate(m, te, n_shots=2048, seed=2025, B=4)
            r["test_spec_rmse_mc2048"], r["test_map_rmse_mc2048"] = mc["spec_rmse"], mc["map_rmse"]
        res[name] = r
        print(name, {k: round(v, 4) for k, v in r.items()}, flush=True)
        del m; torch.cuda.empty_cache()
    v2t = json.load(open(os.path.join(V2, "test_results.json")))
    ms = [v2t[f"mlp_s{s}"] for s in range(3)]
    res["MLP_v2"] = dict(test_spec_rmse=float(np.mean([x["test_spec_rmse"] for x in ms])),
                         test_map_rmse=float(np.mean([x["test_map_rmse"] for x in ms])),
                         test_spec_std=float(np.std([x["test_spec_rmse"] for x in ms], ddof=1)),
                         test_map_std=float(np.std([x["test_map_rmse"] for x in ms], ddof=1)),
                         note="copied from results_v2/test_results.json (scored 2026-11-10 04:55); not re-scored")
    import time
    res["_meta"] = dict(evaluated_at=time.strftime("%Y-%m-%d %H:%M:%S"), n_test=200)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
