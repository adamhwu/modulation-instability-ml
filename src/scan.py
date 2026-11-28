"""Coarse scan of gP0 x input-noise level (closed-form scale/background) on train cases.
Diagnostic for the operating regime and for the dz choice.  Writes results/scan.json."""
import os, sys, json, math, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset
from train import draw_xi, fit_scale, rmse, RES, DEV


def evalset(model, sp, xi, B=8):
    S, Mp = [], []
    with torch.no_grad():
        for i in range(0, sp["seeds"].shape[0], B):
            o = model(sp["seeds"][i:i + B], sp["idx"][i:i + B], xi, use_ckpt=False)
            S.append(o["spec"]); Mp.append(o["map"])
    S = torch.cat(S); Mp = torch.cat(Mp)
    return rmse(S, sp["spec"]).item(), rmse(Mp, sp["map"]).item(), S, Mp


def main():
    ds = Dataset()
    tr = ds.torch_split("train", DEV)
    sub = {k: v[:48] for k, v in tr.items()}
    gen = torch.Generator().manual_seed(11)
    xi = draw_xi(256, 1024, gen)
    out = []
    t0 = time.time()
    for g in (6.0, 9.0, 12.0, 16.0, 20.0, 25.0, 30.0, 39.0):
        for nd in (-80.0, -70.0, -60.0, -50.0, -40.0):
            m = MIModel(PhysConfig(gP0_init=g, noise_db_init=nd), ds.wl, "A", DEV)
            fit_scale(m, sub)
            es, em, _, _ = evalset(m, sub, xi)
            out.append(dict(gP0=g, noise_db=nd, spec=es, map=em, scale=float(m.log_scale), bg=float(m.bg)))
            print(f"gP0 {g:5.1f} noise {nd:5.1f} dB -> spec {es:.4f} map {em:.4f}", flush=True)
    print("scan time", time.time() - t0)
    best = sorted(out, key=lambda r: r["spec"] + r["map"])[:5]
    print("best 5:", best)
    # dz convergence at the best point
    b = best[0]
    conv = {}
    ref = None
    for nl in (616, 308, 154):
        m = MIModel(PhysConfig(gP0_init=b["gP0"], noise_db_init=b["noise_db"], n_layers=nl), ds.wl, "A", DEV)
        with torch.no_grad():
            m.log_scale.fill_(b["scale"]); m.bg.fill_(b["bg"])
        es, em, S, Mp = evalset(m, sub, xi)
        if ref is None:
            ref = (S, Mp)
        conv[nl] = dict(spec=es, map=em, map_vs_616=rmse(Mp, ref[1]).item(),
                        spec_vs_616=rmse(S, ref[0]).item())
        print(f"dz check at best point, {nl} layers: {conv[nl]}")
    json.dump(dict(grid=out, best=best, dz=conv), open(os.path.join(RES, "scan.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
