"""Finalize a run from its best checkpoint (used when a run is stopped early, e.g. once it
has clearly started to overfit).  Produces the same outputs as the end of train.run:
predictions.npz, learned_params.json, final.json.

    python src/finalize.py <name> [reason]
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset
from train import evaluate, RES, DEV


def finalize(name, reason=""):
    out = os.path.join(RES, name)
    cfgd = json.load(open(os.path.join(out, "config.json")))
    ds = Dataset()
    va, te = ds.torch_split("val", DEV), ds.torch_split("test", DEV)
    m = MIModel(PhysConfig(**cfgd["cfg"]), ds.wl, cfgd["variant"], DEV)
    best = torch.load(os.path.join(RES, "checkpoints", f"{name}_best.pt"), map_location=DEV, weights_only=False)
    m.load_state_dict(best["model"])
    fv = evaluate(m, va, n_shots=1024, seed=2024, keep=True)
    ft = evaluate(m, te, n_shots=1024, seed=2025, keep=True)
    np.savez_compressed(os.path.join(out, "predictions.npz"),
                        val_spec=fv.pop("pred_spec"), val_map=fv.pop("pred_map"),
                        test_spec=ft.pop("pred_spec"), test_map=ft.pop("pred_map"))
    params = m.summary()
    params["gamma_eff_z"] = m.gamma_eff().tolist()
    params["noise_psd_db"] = (10 * torch.log10(m.noise_psd())).tolist()
    json.dump(params, open(os.path.join(out, "learned_params.json"), "w"), indent=1)
    hist = json.load(open(os.path.join(out, "history.json")))
    final = dict(name=name, variant=cfgd["variant"], steps=hist[-1]["step"], best_step=best["step"],
                 train_minutes=hist[-1]["t_min"],
                 val_spec_rmse=fv["spec_rmse"], val_map_rmse=fv["map_rmse"],
                 test_spec_rmse=ft["spec_rmse"], test_map_rmse=ft["map_rmse"],
                 val_per_case_spec=fv["spec_rmse_per_case"], val_per_case_map=fv["map_rmse_per_case"],
                 del_lambda=cfgd["del_lambda"], final_shots=1024, stopped_early=reason or True,
                 stage_log=[])
    json.dump(final, open(os.path.join(out, "final.json"), "w"), indent=1)
    try:
        os.remove(os.path.join(out, "train.pid"))
    except OSError:
        pass
    print(f"[{name}] FINALIZED (best step {best['step']}): VAL spec {fv['spec_rmse']:.4f} map {fv['map_rmse']:.4f} "
          f"| TEST spec {ft['spec_rmse']:.4f} map {ft['map_rmse']:.4f}")


if __name__ == "__main__":
    finalize(sys.argv[1], " ".join(sys.argv[2:]))
