"""Post-hoc diagnostics on trained physics models.

1. dz transfer (A only: its z-splines are defined on z, so they transfer to finer grids):
   evaluate the learned parameters at 154 / 308 / 616 layers.
2. Seed sensitivity: RMSE between predictions with the true seeds and with seeds shuffled
   among the val cases, relative to the data's own case-to-case spread.
Writes results/posthoc.json (merged across calls).
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset
from train import evaluate, RES, DEV

OUT = os.path.join(RES, "posthoc.json")


def load(name, n_layers=None):
    cfgd = json.load(open(os.path.join(RES, name, "config.json")))
    cfg = dict(cfgd["cfg"])
    if n_layers:
        cfg["n_layers"] = n_layers
    ds = Dataset()
    m = MIModel(PhysConfig(**cfg), ds.wl, cfgd["variant"], DEV)
    sd = torch.load(os.path.join(RES, "checkpoints", f"{name}_best.pt"), map_location=DEV, weights_only=False)["model"]
    m.load_state_dict(sd)
    return m, ds


def rm(a, b):
    return float(np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).mean()))


def dz_transfer(name="A"):
    ds = Dataset()
    va = ds.torch_split("val", DEV)
    out, preds = {}, {}
    for nl in (154, 308, 616):
        m, _ = load(name, nl)
        e = evaluate(m, va, n_shots=1024, seed=2024, keep=True)
        preds[nl] = (e["pred_spec"], e["pred_map"])
        out[nl] = dict(dz_m=385 / nl, val_spec=e["spec_rmse"], val_map=e["map_rmse"])
        print(f"[dz] {name} {nl} layers: val spec {e['spec_rmse']:.4f} map {e['map_rmse']:.4f}", flush=True)
    for nl in (154, 308):
        out[nl]["spec_vs_616"] = rm(preds[nl][0], preds[616][0])
        out[nl]["map_vs_616"] = rm(preds[nl][1], preds[616][1])
    return out


def seed_sensitivity(name):
    m, ds = load(name)
    va = ds.torch_split("val", DEV)
    e1 = evaluate(m, va, n_shots=1024, seed=2024, keep=True)
    perm = torch.randperm(va["seeds"].shape[0], generator=torch.Generator().manual_seed(5)).to(DEV)
    sh = dict(va)
    sh["seeds"] = va["seeds"][perm]          # same case index (gain drift), different seeds
    e2 = evaluate(m, sh, n_shots=1024, seed=2024, keep=True)
    e3 = evaluate(m, va, n_shots=1024, seed=3033, keep=True)   # noise-only difference
    data_spec_sd = float(np.sqrt(((ds.splits["val"]["spec"] - ds.splits["val"]["spec"].mean(0)) ** 2).mean()))
    data_map_sd = float(np.sqrt(((ds.splits["val"]["map"] - ds.splits["val"]["map"].mean(0)) ** 2).mean()))
    r = dict(spec_change_shuffled=rm(e1["pred_spec"], e2["pred_spec"]),
             map_change_shuffled=rm(e1["pred_map"], e2["pred_map"]),
             spec_change_noise_only=rm(e1["pred_spec"], e3["pred_spec"]),
             map_change_noise_only=rm(e1["pred_map"], e3["pred_map"]),
             data_spec_case_sd=data_spec_sd, data_map_case_sd=data_map_sd,
             pred_spec_case_sd=float(np.sqrt(((e1["pred_spec"] - e1["pred_spec"].mean(0)) ** 2).mean())),
             pred_map_case_sd=float(np.sqrt(((e1["pred_map"] - e1["pred_map"].mean(0)) ** 2).mean())),
             val_spec_shuffled=e2["spec_rmse"], val_map_shuffled=e2["map_rmse"])
    print(f"[seed] {name}: {json.dumps({k: round(v, 4) for k, v in r.items()})}", flush=True)
    return r


def main(args):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for a in args:
        if a.startswith("dz:"):
            res.setdefault("dz_transfer", {})[a[3:]] = dz_transfer(a[3:])
        elif a.startswith("seed:"):
            res.setdefault("seed_sensitivity", {})[a[5:]] = seed_sensitivity(a[5:])
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
