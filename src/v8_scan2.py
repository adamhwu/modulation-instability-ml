"""v8: causal test of the DFT-jitter mechanism in the physics model (frozen BASE, no training).
Each shot's detected spectrum is shifted sideways by sigma_shift * N(0,1) pixels (+ optional stretch
about the pump).  70 val cases, 1,024 shots.  Resumable (results_v8/scan_jitter.json)."""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v7_common as C7, v8_common as C8
from v8_common import V8, DEV

def main():
    t0 = time.time()
    D = C.V5Data(); va = D.torch("val_nb"); vmap = va["map"].cpu().numpy(); vspec = va["spec"].cpu().numpy()
    mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64)
    model = C7.build_v7(D, cond=dict(C7.NOMINAL), latent=True); model.eval()
    S = []
    for nd in (0.0, -5.0, -10.0, -20.0):
        for s1 in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5):
            S.append((nd, s1, 0.0))
    for nd in (0.0, -10.0):
        for s2 in (0.5, 1.0, 2.0, 4.0):
            S.append((nd, 0.0, s2)); S.append((nd, 0.3, s2))
    path = os.path.join(V8, "scan_jitter.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for nd, s1, s2 in S:
        k = f"{nd}|{s1}|{s2}"
        if k in res:
            continue
        model.jit_fixed = (torch.tensor(s1, device=DEV), torch.tensor(s2, device=DEV))
        z = torch.zeros(va["seeds"].shape[0], 4, device=DEV); z[:, 2] = nd
        ps, pm = C7.predict(model, va["seeds"], va["idx"], 1024, 2024, z=z)
        d = C8.decomp(pm, vmap, mu)
        res[k] = dict(noise=nd, shift=s1, stretch=s2, size=d["size"], corr=d["corr"], offdiag_skill=d["offdiag_skill"], spec_rmse=float(np.sqrt(((ps - vspec) ** 2).mean())),
                      map_rmse=float(np.sqrt(((pm - vmap) ** 2).mean())), map_skill=float(1 - ((pm - vmap) ** 2).mean() / ((mu[None] - vmap) ** 2).mean()))
        C.jdump(res, path)
        r = res[k]
        print(f"noise {nd:+5.0f} dB  shift {s1:.1f} px  stretch {s2:.1f} px | pattern corr {r['corr']:+.3f} size {r['size']:.2f} | spec {r['spec_rmse']:.4f} map {r['map_rmse']:.4f} map skill {r['map_skill']:+.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
