"""v11 S0 part 1: the spectrum floor from pairs of measured cases with (nearly) the same inputs.

    python src/v11_floor.py
Uses only the usable non-band pool (no val / test / band-set case).  Per pair of cases (seed order made canonical,
lambda_1 < lambda_2): mean squared spectrum difference y, input distances d_lam^2 = dl1^2 + dl2^2 (nm^2),
d_phi^2 = dp1^2 + dp2^2 (rad^2, circular), acquisition separation |di| (cases).
  E[y] = 2 floor^2 + c_lam d_lam^2 + c_phi d_phi^2      (small distances)
-> floor = sqrt(intercept / 2), from a least-squares fit over all pairs inside a radius (three radii, to check the
extrapolation), overall and with one intercept per acquisition-separation bin.  Repeated
  (b) after subtracting a smooth additive drift per pixel (leave-one-out Gaussian kernel in the case index),
  (c) after undoing a smooth gain + trace-offset drift (fitted to the kernel-smoothed mean spectrum; each case is
      shifted back with a cubic spline and divided by the gain),
  (d) per pair, after fitting the best sideways shift + level between the two members (what a per-acquisition
      offset and power level could explain at most).
Writes results_v11/floor.json and results_v11/floor_data.npz (for the plots).
"""
import os, sys, json, math, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d, shift as nd_shift

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v8_common as C8
from v5_common import ROOT

V11 = os.path.join(ROOT, "results_v11")
NI = 60000
SEP_BINS = [0, 150, 500, 1500, 5000, 15000, 60000]
RADII = [(0.10, 0.60), (0.06, 0.40), (0.04, 0.25)]


def canon(sd):
    sw = sd[:, 0] > sd[:, 1]
    out = sd.copy()
    out[sw, 0], out[sw, 1], out[sw, 2], out[sw, 3] = sd[sw, 1], sd[sw, 0], sd[sw, 3], sd[sw, 2]
    return out


def cdist(a, b):
    d = np.abs(a - b) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def loo_smooth(idx, S, h):
    """Leave-one-out Gaussian-kernel mean of S over the case index (kernel sd h cases)."""
    G = np.zeros((NI, S.shape[1])); W = np.zeros(NI)
    G[idx] = S; W[idx] = 1.0
    num = gaussian_filter1d(G, h, axis=0, mode="constant", truncate=4.0); den = gaussian_filter1d(W, h, mode="constant", truncate=4.0)
    r = int(4.0 * h + 0.5); k0 = 1.0 / np.exp(-0.5 * (np.arange(-r, r + 1) / h) ** 2).sum()
    return (num[idx] - k0 * S) / np.maximum(den[idx] - k0, 1e-9)[:, None]


def fit(y, dl2, dp2, sep=None):
    """y (n,) or (n, P).  Returns intercept(s), slopes; with sep: one intercept per separation bin."""
    if sep is None:
        X = np.stack([np.ones_like(dl2), dl2, dp2], 1)
    else:
        b = np.digitize(sep, SEP_BINS[1:-1])
        X = np.concatenate([np.eye(len(SEP_BINS) - 1)[b], dl2[:, None], dp2[:, None]], 1)
    co, *_ = np.linalg.lstsq(X, y, rcond=None)
    return co


def boot_floor(y, dl2, dp2, n_boot=200, seed=0):
    rng = np.random.default_rng(seed); n = len(y); out = []
    X = np.stack([np.ones_like(dl2), dl2, dp2], 1)
    for _ in range(n_boot):
        r = rng.integers(0, n, n)
        co, *_ = np.linalg.lstsq(X[r], y[r], rcond=None)
        out.append(math.sqrt(max(co[0], 0) / 2))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    t0 = time.time()
    D = C.V5Data(); rows = C8.usable_pool(D)
    sd = canon(np.asarray(D.pool["seeds"])[rows].astype(np.float64)); idx = np.asarray(D.pool["idx"])[rows].astype(np.int64)
    S = np.asarray(D.pool["spec"])[rows].astype(np.float64) / D.ds.spec_norm if np.asarray(D.pool["spec"][:10]).max() < 0.2 else np.asarray(D.pool["spec"])[rows].astype(np.float64)
    tr = D.arrays("train")
    j = np.searchsorted(idx, tr["idx"][:5]); assert np.allclose(S[j], tr["spec"][:5], atol=1e-6), "pool spectra are not in the normalised units"
    n = len(S); print("usable non-band pool cases:", n, "| RMS spectrum", np.sqrt((S ** 2).mean()).round(4), "| RMS about the pool mean", np.sqrt(((S - S.mean(0)) ** 2).mean()).round(4))
    res = dict(n_cases=int(n), rms_about_mean=float(np.sqrt(((S - S.mean(0)) ** 2).mean())))

    # ---------------------------------------------------------------- drift estimates
    best = None
    for h in (50, 100, 200, 400, 800, 1600, 3200):
        Mh = loo_smooth(idx, S, h)
        v = float(((S - Mh) ** 2).mean())
        print(f"additive drift, kernel sd {h:5d} cases: leave-one-out mean squared residual {v:.6f} (global mean: {((S - S.mean(0)) ** 2).mean():.6f})")
        if best is None or v < best[0]:
            best = (v, h, Mh)
    h_add, M_add = best[1], best[2]
    res["additive_drift"] = dict(kernel_sd=h_add, var_removed=float(1 - best[0] / ((S - S.mean(0)) ** 2).mean()))
    S_add = S - M_add + S.mean(0)
    # gain + offset drift from the smoothed mean spectrum (kernel sd 400 cases, leave-one-out)
    mbar = S.mean(0); dm = np.gradient(mbar)
    best = None
    for h in (100, 200, 400, 800, 1600):
        Mh = loo_smooth(idx, S, h)
        X = np.stack([mbar, -dm], 1)
        co, *_ = np.linalg.lstsq(X, Mh.T, rcond=None)                       # (2, n): gain g, g * delta
        g = co[0]; dl = co[1] / co[0]
        # score: residual of each case after the linearised correction of the POOL-mean part
        pred = M_h = None
        corr = S - ((g - 1)[:, None] * mbar[None] - (g * dl)[:, None] * dm[None])
        v = float(((corr - mbar) ** 2).mean())
        print(f"gain+offset drift, kernel sd {h:5d}: gain sd {g.std():.4f}, offset sd {dl.std():.3f} px (range {dl.min():+.2f}..{dl.max():+.2f}); mean-part corrected residual {v:.6f}")
        if best is None or v < best[0]:
            best = (v, h, g, dl)
    h_go, g_dr, d_dr = best[1], best[2], best[3]
    S_go = np.stack([nd_shift(S[i], -d_dr[i], order=3, mode="nearest") for i in range(n)]) / g_dr[:, None]
    res["gain_offset_drift"] = dict(kernel_sd=h_go, gain_sd=float(g_dr.std()), offset_sd_px=float(d_dr.std()), offset_range=[float(d_dr.min()), float(d_dr.max())],
                                    rms_about_mean_after=float(np.sqrt(((S_go - S_go.mean(0)) ** 2).mean())))
    print("after undoing gain+offset drift: RMS about the mean", res["gain_offset_drift"]["rms_about_mean_after"])

    # ---------------------------------------------------------------- pairs
    rl, rp = RADII[0]
    pairs = cKDTree(sd[:, :2]).query_pairs(rl, p=np.inf, output_type="ndarray")
    a, b = pairs[:, 0], pairs[:, 1]
    dp1, dp2_ = cdist(sd[a, 2], sd[b, 2]), cdist(sd[a, 3], sd[b, 3])
    ok = (dp1 < rp) & (dp2_ < rp)
    a, b, dp1, dp2_ = a[ok], b[ok], dp1[ok], dp2_[ok]
    dl1, dl2_ = np.abs(sd[a, 0] - sd[b, 0]), np.abs(sd[a, 1] - sd[b, 1])
    dL, dP = dl1 ** 2 + dl2_ ** 2, dp1 ** 2 + dp2_ ** 2
    sep = np.abs(idx[a] - idx[b])
    print("pairs within", RADII[0], ":", len(a))
    variants = dict(raw=S, additive=S_add, gain_offset=S_go)
    Y = {}
    for nm, Sv in variants.items():
        dS = Sv[a] - Sv[b]
        Y[nm] = dS ** 2                                                                  # (pairs, 82)
    # (d) per pair: best shift + level between the members
    m = 0.5 * (S[a] + S[b]); gm = np.gradient(m, axis=1); d = S[a] - S[b]
    mm, mg, gg = (m * m).sum(1), (m * gm).sum(1), (gm * gm).sum(1); dm_, dg_ = (d * m).sum(1), (d * gm).sum(1)
    det = mm * gg - mg ** 2
    c_m, c_g = (dm_ * gg - dg_ * mg) / det, (dg_ * mm - dm_ * mg) / det
    Y["pair_shift_level"] = (d - c_m[:, None] * m - c_g[:, None] * gm) ** 2
    lvl = c_m; shf = c_g
    out = {}
    for nm, y in Y.items():
        ym = y.mean(1)
        rec = dict(radii={})
        for (ql, qp) in RADII:
            s_ = (np.maximum(dl1, dl2_) < ql) & (np.maximum(dp1, dp2_) < qp)
            co = fit(ym[s_], dL[s_], dP[s_])
            rec["radii"][f"{ql}nm_{qp}rad"] = dict(n=int(s_.sum()), floor=float(math.sqrt(max(co[0], 0) / 2)), c_lam=float(co[1]), c_phi=float(co[2]), ci95=boot_floor(ym[s_], dL[s_], dP[s_]),
                                                  raw_rms_diff=float(math.sqrt(ym[s_].mean())))
        ql, qp = RADII[1]
        s_ = (np.maximum(dl1, dl2_) < ql) & (np.maximum(dp1, dp2_) < qp)
        co = fit(ym[s_], dL[s_], dP[s_], sep[s_])
        nb = len(SEP_BINS) - 1
        bcount = np.bincount(np.digitize(sep[s_], SEP_BINS[1:-1]), minlength=nb)
        rec["by_separation"] = dict(bins=SEP_BINS, n=bcount.tolist(), floor=[float(math.sqrt(max(v, 0) / 2)) for v in co[:nb]])
        cop = fit(y[s_], dL[s_], dP[s_])                                                  # per pixel
        rec["floor_per_pixel"] = np.sqrt(np.clip(cop[0], 0, None) / 2).tolist()
        out[nm] = rec
        print(f"[{nm}] floor by radius: " + " | ".join(f"{k}: {v['floor']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] (n={v['n']}, raw diff/sqrt2 {v['raw_rms_diff'] / math.sqrt(2):.4f})" for k, v in rec["radii"].items()))
        print(f"[{nm}] floor by acquisition separation {SEP_BINS}: " + " ".join(f"{v:.4f}" for v in rec["by_separation"]["floor"]) + f"  (pairs per bin {bcount.tolist()})")
    # how do the fitted pair shift / level depend on the acquisition separation?
    ql, qp = RADII[1]
    s_ = (np.maximum(dl1, dl2_) < ql) & (np.maximum(dp1, dp2_) < qp)
    bs = np.digitize(sep[s_], SEP_BINS[1:-1])
    out["pair_fit_by_separation"] = dict(bins=SEP_BINS, shift_rms_px=[float(np.sqrt((shf[s_][bs == k] ** 2).mean())) if (bs == k).any() else None for k in range(len(SEP_BINS) - 1)],
                                         level_rms=[float(np.sqrt((lvl[s_][bs == k] ** 2).mean())) if (bs == k).any() else None for k in range(len(SEP_BINS) - 1)])
    print("pair-fitted shift RMS (px) by separation:", [None if v is None else round(v, 3) for v in out["pair_fit_by_separation"]["shift_rms_px"]])
    print("pair-fitted level RMS by separation:   ", [None if v is None else round(v, 4) for v in out["pair_fit_by_separation"]["level_rms"]])
    res["floors"] = out
    # binned curve for the plot: scaled distance rho^2 = c_lam d_lam^2 + c_phi d_phi^2 (in units of squared spectrum difference)
    r0 = out["raw"]["radii"][f"{RADII[0][0]}nm_{RADII[0][1]}rad"]
    rho2 = r0["c_lam"] * dL + r0["c_phi"] * dP
    edges = np.quantile(rho2, np.linspace(0, 1, 26))
    bi = np.clip(np.digitize(rho2, edges[1:-1]), 0, 24)
    curve = {nm: [float(Y[nm].mean(1)[bi == k].mean()) for k in range(25)] for nm in Y}
    near_t = sep < 500
    curve_near = {nm: [float(Y[nm].mean(1)[(bi == k) & near_t].mean()) if ((bi == k) & near_t).sum() > 5 else float("nan") for k in range(25)] for nm in Y}
    np.savez_compressed(os.path.join(V11, "floor_data.npz"), rho2=np.array([rho2[bi == k].mean() for k in range(25)]), **{"curve_" + k: np.array(v) for k, v in curve.items()},
                        **{"near_" + k: np.array(v) for k, v in curve_near.items()}, idx=idx, gain=g_dr, offset=d_dr, mbar=mbar)
    res["minutes"] = (time.time() - t0) / 60
    C.jdump(res, os.path.join(V11, "floor.json"))
    print(f"done in {res['minutes']:.1f} min")


if __name__ == "__main__":
    main()
