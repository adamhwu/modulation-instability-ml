"""v11 S0 part 2: anatomy of the spectrum error of v9 L1, the v9 16-head bridge and the v5 LL^T reference.

    python src/v11_anatomy.py          (CPU; val_nb and the 2,989 training cases; no test / band labels)
For each model, on val (out of sample) and on the training cases (in sample, shows bias / memorising):
  - RMSE overall, per region (8 pixel bands + pump edge), per pixel;
  - what a per-case oracle offset, gain, or offset + gain fit removes (the unpredictable acquisition part);
  - learnable part per pixel = model MSE - floor^2 (seeds-only pair floor per pixel from v11_floor.py);
  - correlation of the residuals between models, and the RMS of the part they share;
  - time structure: fitted per-case offset / gain of L1 on the training cases vs the case index (lag
    autocorrelation, leave-one-out kernel R^2), and how much of the VAL residual the training cases near in
    time predict.
Writes results_v11/anatomy.json and anatomy_data.npz.
"""
import os, sys, json, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v9_common as C9
import v9_bridge as BR
import v5_ref as R
import v11_common as K
from v5_common import DEV
from v11_common import V11

BRIDGE = [f"sum_seeds__W_s0__h{h}" for h in range(8)] + [f"sum_seeds__L1_s0__h{h}" for h in range(8)]


def preds(D):
    out = {}
    for split in ("val_nb", "train"):
        c = C9.load_cache("L1_s0", split); assert np.array_equal(c["idx"], D.idx[split])
        out[("L1", split)] = c["spec"].astype(np.float64)
        bs = [BR.predict(h, D, split)[0] for h in BRIDGE]
        out[("bridge", split)] = np.mean(bs, 0).astype(np.float64)
        inp = D.torch_inputs(split); ls = []
        for s in range(3):
            ck = torch.load(os.path.join(C.CK5, f"ref_llt_s{s}.pt"), map_location=DEV, weights_only=False)
            net = R.build(False, D.torch("train")); net.load_state_dict(ck["state"]); net.eval()
            with torch.no_grad():
                ls.append(net(R.make_x(inp["seeds"], inp["idx"], ck["mu"].to(DEV), ck["sd"].to(DEV)))[0].cpu().numpy())
        out[("LLT", split)] = np.mean(ls, 0).astype(np.float64)
        out[("LLT_single", split)] = ls[0].astype(np.float64)
    return out


def main():
    D = C.V5Data()
    fl = json.load(open(os.path.join(V11, "floor.json"), encoding="utf-8"))
    fpp = np.array(fl["floors"]["raw"]["floor_per_pixel"]); fpp_t = np.array(fl["floors"]["gain_offset"]["floor_per_pixel"])
    floor = fl["floors"]["raw"]["radii"]["0.06nm_0.4rad"]["floor"]
    P = preds(D)
    tgt = {s: D.arrays(s) for s in ("val_nb", "train")}
    res = dict(regions=K.region_names(D), floor_seeds_only=floor, floor_per_pixel=fpp.tolist(), models={})
    R_ = {}
    for (m, split), ps in P.items():
        y = tgt[split]["spec"]
        met, cm = K.spec_metrics(ps, y, D)
        met["ci95"] = K.boot_ci(cm)
        se = np.array(met["per_pixel_mse"])
        met["learnable_per_pixel"] = (se - fpp ** 2).tolist()
        met["learnable_rms"] = float(math.sqrt(max((se - fpp ** 2).mean(), 0)))
        met["learnable_by_region"] = [float((se - fpp ** 2)[b].sum() / 82) for b in K.BANDS] + [float((se - fpp ** 2)[K.pump_edge(D)].sum() / 82)]
        res["models"][f"{m}|{split}"] = met
        R_[(m, split)] = y - ps
        print(f"{m:11s} {split:6s} spec {met['spec_rmse']:.4f} [{met['ci95'][0]:.4f}, {met['ci95'][1]:.4f}] | oracle offset {met['al_spec_rmse']:.4f} gain {met['gain_spec_rmse']:.4f} both {met['both_spec_rmse']:.4f} "
              f"| learnable (model^2 - floor^2)^0.5 {met['learnable_rms']:.4f} | regions " + " ".join(f"{v:.3f}" for v in met["region_rmse"]))
    # shared error
    sh = {}
    for split in ("val_nb", "train"):
        ms = ["L1", "bridge", "LLT"]
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = R_[(ms[i], split)], R_[(ms[j], split)]
                cab = float((a * b).mean())
                sh[f"{ms[i]}~{ms[j]}|{split}"] = dict(corr=float(cab / math.sqrt((a * a).mean() * (b * b).mean())), shared_rms=float(math.sqrt(max(cab, 0))),
                                                     shared_rms_per_region=[float(math.sqrt(max((a * b)[:, r].mean(), 0))) for r in K.BANDS + [K.pump_edge(D)]])
                print(f"shared error {ms[i]}~{ms[j]} {split}: corr {sh[f'{ms[i]}~{ms[j]}|{split}']['corr']:.3f}, shared RMS {sh[f'{ms[i]}~{ms[j]}|{split}']['shared_rms']:.4f} (seeds-only floor {floor:.4f})")
    res["shared"] = sh
    # time structure of the L1 / bridge / LLT residual on the training cases
    ti = tgt["train"]["idx"].astype(np.float64); vi = tgt["val_nb"]["idx"].astype(np.float64)
    o = np.argsort(ti)
    tstruct = {}
    for m in ("L1", "bridge", "LLT"):
        of = K.oracle_fits(P[(m, "train")], tgt["train"]["spec"]); ov = K.oracle_fits(P[(m, "val_nb")], tgt["val_nb"]["spec"])
        rec = {}
        for nm, a_tr, a_va in (("offset_px", of["d_both"], ov["d_both"]), ("gain", of["g_both"], ov["g_both"])):
            x = a_tr[o]
            ac = [float(np.corrcoef(x[:-l], x[l:])[0, 1]) for l in (1, 2, 5, 10, 25, 50, 150)]
            best = None
            for h in (30, 100, 300, 1000, 3000):
                W = np.exp(-0.5 * ((ti[:, None] - ti[None, :]) / h) ** 2); np.fill_diagonal(W, 0.0)
                g = (W @ a_tr) / np.maximum(W.sum(1), 1e-12)
                r2 = 1 - ((a_tr - g) ** 2).sum() / ((a_tr - a_tr.mean()) ** 2).sum()
                Wv = np.exp(-0.5 * ((vi[:, None] - ti[None, :]) / h) ** 2)
                gv = (Wv @ a_tr) / np.maximum(Wv.sum(1), 1e-12)
                r2v = 1 - ((a_va - gv) ** 2).sum() / ((a_va - a_tr.mean()) ** 2).sum()
                if best is None or r2 > best[0]:
                    best = (float(r2), h, float(r2v))
            rec[nm] = dict(sd_train=float(a_tr.std()), sd_val=float(a_va.std()), mean_train=float(a_tr.mean()), lag_autocorr=dict(zip(["1", "2", "5", "10", "25", "50", "150"], ac)),
                           loo_kernel_r2=best[0], kernel_sd_cases=best[1], val_r2_from_train_neighbours=best[2])
            print(f"[{m}] fitted {nm}: train sd {a_tr.std():.3f} (val {a_va.std():.3f}); lag autocorr (1,2,5,10,25,50,150 training cases) {np.round(ac, 2).tolist()}; "
                  f"leave-one-out kernel R2 {best[0]:.3f} at sd {best[1]} cases; val R2 from training neighbours {best[2]:.3f}")
        # residual: how much of the val residual do the time-neighbouring TRAINING residual directions predict?  (level s, slope s')
        tstruct[m] = rec
    res["time_structure"] = tstruct
    C.jdump(res, os.path.join(V11, "anatomy.json"))
    np.savez_compressed(os.path.join(V11, "anatomy_data.npz"), **{f"{m}_{s}": v for (m, s), v in P.items()}, y_val=tgt["val_nb"]["spec"], y_train=tgt["train"]["spec"],
                        idx_val=tgt["val_nb"]["idx"], idx_train=tgt["train"]["idx"], seeds_val=tgt["val_nb"]["seeds"], seeds_train=tgt["train"]["seeds"])
    print("anatomy written")


if __name__ == "__main__":
    main()
