"""v11 S0 part 3: time structure of what the seeds do not determine (usable non-band pool only).

    python src/v11_drift.py
1. Pair floor vs acquisition separation at fine resolution.  Pairs within a wide radius (0.15 nm, 0.8 rad); the
   seeds are independent of the case index, so the DIFFERENCE between separation bins is free of the input-distance
   term:  floor^2(sep) = floor^2(all) + [mean y(sep) - mean y(all)] / 2.
2. Leave-one-out k-nearest-neighbour reference (seeds only, neighbours from any time) for every pool case; residual
   -> per-case fitted trace offset (px) and gain, and the scores of the first 6 principal residual modes.
   Autocorrelation of these series against the lag in case index, and how well a leave-one-out kernel average over
   cases near in time predicts them, (a) from all pool cases, (b) from the 2,989 training cases only.
Writes results_v11/drift.json and drift_data.npz.
"""
import os, sys, json, math, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v8_common as C8
from v11_floor import canon, cdist
from v11_common import V11

SEP = [0, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 60000]
LAGS = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800, 1200, 2000, 3000, 5000, 8000, 12000, 20000]


def lag_corr(idx, x, lags, tol=0.0):
    """Correlation of x between cases whose index differs by exactly `lag` (cases missing from the pool are skipped)."""
    full = np.full(60000, np.nan); full[idx] = x - np.nanmean(x)
    out = []
    for l in lags:
        a, b = full[:-l], full[l:]
        ok = np.isfinite(a) & np.isfinite(b)
        out.append(float((a[ok] * b[ok]).mean() / np.nanvar(full)))
    return out


def kern_pred(t_src, x_src, t_dst, h, loo=False):
    """Gaussian-kernel average over the case index (sd h cases) of x_src at times t_dst.  Chunked."""
    out = np.empty((len(t_dst),) + x_src.shape[1:])
    for i in range(0, len(t_dst), 2000):
        d = t_dst[i:i + 2000, None] - t_src[None, :]
        W = np.exp(-0.5 * (d / h) ** 2)
        if loo:
            W[d == 0] = 0.0
        out[i:i + 2000] = (W @ x_src) / np.maximum(W.sum(1), 1e-12)[:, None] if x_src.ndim > 1 else (W @ x_src) / np.maximum(W.sum(1), 1e-12)
    return out


def main():
    t0 = time.time()
    D = C.V5Data(); rows = C8.usable_pool(D)
    sd = canon(np.asarray(D.pool["seeds"])[rows].astype(np.float64)); idx = np.asarray(D.pool["idx"])[rows].astype(np.int64)
    S = np.asarray(D.pool["spec"])[rows].astype(np.float64)
    n = len(S)
    res = {}
    # ------------------------------------------------ 1. pair floor vs separation (wide radius)
    fl = json.load(open(os.path.join(V11, "floor.json"), encoding="utf-8"))
    f_all = fl["floors"]["raw"]["radii"]["0.06nm_0.4rad"]["floor"]
    pairs = cKDTree(sd[:, :2]).query_pairs(0.15, p=np.inf, output_type="ndarray")
    a, b = pairs[:, 0], pairs[:, 1]
    ok = (cdist(sd[a, 2], sd[b, 2]) < 0.8) & (cdist(sd[a, 3], sd[b, 3]) < 0.8)
    a, b = a[ok], b[ok]
    y = ((S[a] - S[b]) ** 2).mean(1); sep = np.abs(idx[a] - idx[b])
    yb_all = y.mean()
    bi = np.digitize(sep, SEP[1:-1])
    rec = dict(bins=SEP, n=[], floor=[], se=[])
    for k in range(len(SEP) - 1):
        s_ = bi == k
        d = (y[s_].mean() - yb_all) / 2 if s_.any() else float("nan")
        v = f_all ** 2 + d
        rec["n"].append(int(s_.sum())); rec["floor"].append(float(math.sqrt(max(v, 0))))
        rec["se"].append(float(y[s_].std() / math.sqrt(max(s_.sum(), 1)) / 2 / (2 * math.sqrt(max(v, 1e-9)))) if s_.any() else float("nan"))
    res["floor_vs_separation"] = rec
    print("pairs (0.15 nm, 0.8 rad):", len(a))
    print("floor vs acquisition separation:")
    for k in range(len(SEP) - 1):
        print(f"   {SEP[k]:6d}-{SEP[k + 1]:6d} cases: floor {rec['floor'][k]:.4f} +- {rec['se'][k]:.4f}  (n = {rec['n'][k]})")
    # ------------------------------------------------ 2. kNN reference and residual series
    r0 = fl["floors"]["raw"]["radii"]["0.1nm_0.6rad"]
    sl, sp_ = math.sqrt(r0["c_lam"]), math.sqrt(r0["c_phi"])                      # sensitivities per nm / per rad
    F = np.concatenate([sd[:, :2] * sl, np.cos(sd[:, 2:]) * sp_, np.sin(sd[:, 2:]) * sp_], 1)
    Fs = np.concatenate([sd[:, [1, 0]] * sl, np.cos(sd[:, [3, 2]]) * sp_, np.sin(sd[:, [3, 2]]) * sp_], 1)   # exchanged seeds (cases near lambda_1 = lambda_2)
    tree = cKDTree(F)
    k = 8
    dist, nb = tree.query(F, k + 1)
    dist, nb = dist[:, 1:], nb[:, 1:]
    w = 1.0 / (dist ** 2 + (0.5 * np.median(dist[:, 0])) ** 2); w /= w.sum(1, keepdims=True)
    ref = (w[:, :, None] * S[nb]).sum(1)
    R = S - ref
    print(f"kNN (k={k}) leave-one-out seeds-only reference: RMSE {np.sqrt((R ** 2).mean()):.4f}  (pair floor {f_all:.4f}; median neighbour distance {np.median(dist):.4f} in spectrum-RMS units)")
    g_ref = np.gradient(ref, axis=1)
    mm, mg, gg = (ref * ref).sum(1), (ref * g_ref).sum(1), (g_ref * g_ref).sum(1); dm_, dg_ = (R * ref).sum(1), (R * g_ref).sum(1)
    det = mm * gg - mg ** 2
    gain = (dm_ * gg - dg_ * mg) / det; off = -(dg_ * mm - dm_ * mg) / det
    R2 = R - gain[:, None] * ref + off[:, None] * g_ref
    print(f"per-case fitted offset sd {off.std():.3f} px, gain sd {gain.std():.4f}; residual after both {np.sqrt((R2 ** 2).mean()):.4f}")
    U, sv, Vt = np.linalg.svd(R - R.mean(0), full_matrices=False)
    ev = sv ** 2 / (sv ** 2).sum()
    sc = (R - R.mean(0)) @ Vt[:6].T
    series = dict(offset_px=off, gain=gain, **{f"pc{i + 1}": sc[:, i] for i in range(6)})
    res["pca_var_share"] = ev[:8].tolist()
    tr_idx = D.idx["train"]; is_tr = np.isin(idx, tr_idx)
    ts = {}
    t_all = idx.astype(np.float64)
    for nm, x in series.items():
        ac = lag_corr(idx, x, LAGS)
        rec = dict(sd=float(x.std()), lag_autocorr=dict(zip([str(l) for l in LAGS], ac)), pred_all={}, pred_train={})
        for h in (2, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120):
            pa = kern_pred(t_all, x, t_all, h, loo=True)
            rec["pred_all"][str(h)] = float(1 - ((x - pa) ** 2).mean() / x.var())
            if h >= 10:
                pt = kern_pred(t_all[is_tr], x[is_tr], t_all[~is_tr], h)
                rec["pred_train"][str(h)] = float(1 - ((x[~is_tr] - pt) ** 2).mean() / x[~is_tr].var())
        ts[nm] = rec
        ba = max(rec["pred_all"].items(), key=lambda kv: kv[1]); bt = max(rec["pred_train"].items(), key=lambda kv: kv[1])
        print(f"[{nm:9s}] sd {x.std():.4f} | autocorr at lag 1,3,10,30,120,500,2000,8000,20000: " + " ".join(f"{rec['lag_autocorr'][str(l)]:+.2f}" for l in (1, 3, 12, 30, 120, 500, 2000, 8000, 20000))
              + f" | time-neighbour R2: all pool cases {ba[1]:.3f} (kernel sd {ba[0]}), 2,989 training cases only {bt[1]:.3f} (kernel sd {bt[0]})")
    res["series"] = ts
    # how much of the residual do time-neighbours explain in total?  (spectrum space, linear smoother of the residual itself)
    tot = {}
    for h in (5, 20, 80, 320, 1280):
        pa = kern_pred(t_all, R, t_all, h, loo=True)
        pt = kern_pred(t_all[is_tr], R[is_tr], t_all[~is_tr], h)
        tot[str(h)] = dict(all=float(np.sqrt(((R - pa) ** 2).mean())), train=float(np.sqrt(((R[~is_tr] - pt) ** 2).mean())))
        print(f"residual after subtracting the kernel average (sd {h} cases) of the neighbours' residuals: from all cases {tot[str(h)]['all']:.4f}, from training cases {tot[str(h)]['train']:.4f}   (no correction {np.sqrt((R ** 2).mean()):.4f})")
    res["residual_smoothing"] = tot
    res["knn_rmse"] = float(np.sqrt((R ** 2).mean()))
    np.savez_compressed(os.path.join(V11, "drift_data.npz"), idx=idx, offset=off, gain=gain, scores=sc, modes=Vt[:6], lags=np.array(LAGS))
    res["minutes"] = (time.time() - t0) / 60
    C.jdump(res, os.path.join(V11, "drift.json"))
    print(f"done in {res['minutes']:.1f} min")


if __name__ == "__main__":
    main()
