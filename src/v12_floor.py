"""v12: independent pair-based floors for the spectrum AND the map (usable non-band pool, no locked case).

    python src/v12_floor.py        (CPU)
Pairs of cases with near-identical inputs (canonical seed order; |d lambda| < 0.06 nm, |d phi| < 0.4 rad):
E[mean squared difference] = 2 floor^2 + c_lam d_lam^2 + c_phi d_phi^2  ->  floor = sqrt(intercept / 2).
Map: the 3,003 off-diagonal upper-triangle elements (|i - j| > 4), (r + 1) / 2 units.  Per-pixel / per-block floors.
Floor vs acquisition separation: wide pairs (0.15 nm, 0.8 rad); floor^2(sep) = floor^2 + [mean y(sep) - mean y] / 2
(the seeds are independent of the case index, so the input-distance term cancels between separation bins).
Writes results_v12/floor_v12.json.
"""
import os, sys, json, math, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v8_common as C8
import v12_lib as L

SEP = [0, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 60000]


def cd(a, b):
    d = np.abs(a - b) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def pairs_within(sd, rl, rp):
    p = cKDTree(sd[:, :2]).query_pairs(rl, p=np.inf, output_type="ndarray")
    a, b = p[:, 0], p[:, 1]
    ok = (cd(sd[a, 2], sd[b, 2]) < rp) & (cd(sd[a, 3], sd[b, 3]) < rp)
    return a[ok], b[ok]


def main():
    t0 = time.time()
    D = C.V5Data(); rows = C8.usable_pool(D)
    sd = L.canon(np.asarray(D.pool["seeds"])[rows]); idx = np.asarray(D.pool["idx"])[rows].astype(np.int64)
    S = np.asarray(D.pool["spec"])[rows].astype(np.float64)
    I, J = L.iu()
    print("loading maps of", len(rows), "cases", flush=True)
    Mp = np.empty((len(rows), len(I)), np.float16)
    r = D.pool["r"]
    for a in range(0, len(rows), 2000):
        blk = np.asarray(r[rows[a:a + 2000]], dtype=np.float32)
        Mp[a:a + 2000] = ((blk[:, I, J] + 1) / 2).astype(np.float16)
    print(f"maps loaded ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res = {}
    a, b = pairs_within(sd, 0.06, 0.4)
    dL = (sd[a, 0] - sd[b, 0]) ** 2 + (sd[a, 1] - sd[b, 1]) ** 2; dP = cd(sd[a, 2], sd[b, 2]) ** 2 + cd(sd[a, 3], sd[b, 3]) ** 2
    X = np.stack([np.ones_like(dL), dL, dP], 1)
    blocks = L.map_blocks()
    for nm, A in (("spec", S), ("map", Mp)):
        Y = np.zeros((len(a), A.shape[1]))
        for k in range(0, len(a), 5000):
            Y[k:k + 5000] = (A[a[k:k + 5000]].astype(np.float64) - A[b[k:k + 5000]].astype(np.float64)) ** 2
        co, *_ = np.linalg.lstsq(X, Y.mean(1), rcond=None)
        rng = np.random.default_rng(0); bs = []
        for _ in range(200):
            q = rng.integers(0, len(a), len(a)); c_, *_ = np.linalg.lstsq(X[q], Y.mean(1)[q], rcond=None); bs.append(math.sqrt(max(c_[0], 0) / 2))
        cp, *_ = np.linalg.lstsq(X, Y, rcond=None)
        rec = dict(n_pairs=int(len(a)), floor=float(math.sqrt(max(co[0], 0) / 2)), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   c_lam=float(co[1]), c_phi=float(co[2]), floor_sq_per_comp=np.clip(cp[0] / 2, 0, None).tolist() if nm == "spec" else None)
        if nm == "spec":
            rec["floor_by_band"] = [float(math.sqrt(max(cp[0][g].mean(), 0) / 2)) for g in L.BANDS]
        else:
            rec["floor_by_block"] = [float(math.sqrt(max(cp[0][g].mean(), 0) / 2)) for g in blocks]
        res[nm] = rec
        print(f"[{nm}] floor {rec['floor']:.4f} [{rec['ci95'][0]:.4f}, {rec['ci95'][1]:.4f}] from {len(a)} pairs", flush=True)
        del Y
    # separation dependence (wide pairs)
    a, b = pairs_within(sd, 0.15, 0.8)
    sep = np.abs(idx[a] - idx[b]); bi = np.digitize(sep, SEP[1:-1])
    for nm, A in (("spec", S), ("map", Mp)):
        y = np.zeros(len(a))
        for k in range(0, len(a), 20000):
            y[k:k + 20000] = ((A[a[k:k + 20000]].astype(np.float32) - A[b[k:k + 20000]].astype(np.float32)) ** 2).mean(1)
        f0 = res[nm]["floor"]; ya = y.mean()
        res[nm]["by_separation"] = dict(bins=SEP, n=[int((bi == k).sum()) for k in range(len(SEP) - 1)],
                                        floor=[float(math.sqrt(max(f0 ** 2 + (y[bi == k].mean() - ya) / 2, 0))) if (bi == k).any() else None for k in range(len(SEP) - 1)])
        print(f"[{nm}] floor by separation {SEP}: " + " ".join(f"{v:.4f}" for v in res[nm]["by_separation"]["floor"]), flush=True)
    res["minutes"] = (time.time() - t0) / 60
    C.jdump(res, os.path.join(L.V12, "floor_v12.json"))
    print(f"done in {res['minutes']:.1f} min")


if __name__ == "__main__":
    main()
