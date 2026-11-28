"""v8 step 1: how reproducible is the seed-specific part of a measured map?
Pairs of usable pool cases (non-band, not test, not band set) with nearly the same seed wavelengths
and phases.  R = pooled correlation of (map - train mean) between the two members, off-diagonal.
With independent measurement noise, R = share of the seed-specific variance that is repeatable,
sqrt(R) = the pattern correlation a perfect noise-free model would reach, R = its off-diagonal skill.
"""
import os, sys, json, math
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v8_common as C8
from v8_common import V8, OFF


def cdist(a, b):
    d = np.abs(a - b) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def main():
    D = C.V5Data()
    rows = C8.usable_pool(D)
    sd = np.asarray(D.pool["seeds"])[rows].astype(np.float64); pidx = np.asarray(D.pool["idx"])[rows]
    mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64)[OFF]
    pairs = cKDTree(sd[:, :2]).query_pairs(0.1, p=np.inf, output_type="ndarray")
    dl = np.abs(sd[pairs[:, 0], :2] - sd[pairs[:, 1], :2]).max(1)
    dp = np.maximum(cdist(sd[pairs[:, 0], 2], sd[pairs[:, 1], 2]), cdist(sd[pairs[:, 0], 3], sd[pairs[:, 1], 3]))
    di = np.abs(pidx[pairs[:, 0]] - pairs[:, 1] * 0 - pidx[pairs[:, 1]])
    print("usable cases", len(rows), "pairs within 0.1 nm", len(pairs), flush=True)
    rng = np.random.default_rng(0)
    cache = {}

    def anom(r):
        if r not in cache:
            cache[r] = ((np.asarray(D.pool["r"][rows[r]], dtype=np.float64) + 1) / 2)[OFF] - mu
        return cache[r]

    def rel(sel, nmax=1500):
        k = np.nonzero(sel)[0]
        if len(k) > nmax:
            k = rng.choice(k, nmax, replace=False)
        if len(k) < 20:
            return None
        num = pa = pb = 0.0; per = []
        for a, b in pairs[k]:
            x, y = anom(int(a)), anom(int(b))
            num += (x * y).sum(); pa += (x * x).sum(); pb += (y * y).sum()
            per.append((x * y).sum() / math.sqrt((x * x).sum() * (y * y).sum()))
        R = num / math.sqrt(pa * pb)
        return dict(n_pairs=int(len(k)), R=float(R), ceiling_corr=float(math.sqrt(max(R, 0))), median_pair_corr=float(np.median(per)),
                    se=float(np.std(per) / math.sqrt(len(per))))
    out = dict(n_usable=int(len(rows)), bins=[])
    for tl in (0.03, 0.05, 0.1):
        for tp in (0.1, 0.2, 0.4, 0.8, 4.0):
            r = rel((dl < tl) & (dp < tp))
            if r:
                r.update(tol_nm=tl, tol_rad=tp); out["bins"].append(r)
                print(f"tol {tl:.2f} nm, {tp:.1f} rad: {r['n_pairs']:5d} pairs  R {r['R']:.3f}  ceiling corr {r['ceiling_corr']:.3f}  (median per-pair {r['median_pair_corr']:.3f} +- {r['se']:.3f})", flush=True)
    base = (dl < 0.05) & (dp < 0.2)
    q = np.quantile(di[base], [1 / 3, 2 / 3])
    out["drift"] = []
    for nm, sel in (("near in time", di <= q[0]), ("middle", (di > q[0]) & (di <= q[1])), ("far in time", di > q[1])):
        r = rel(base & sel)
        if r:
            r.update(label=nm, idx_gap=[float(di[base & sel].min()), float(di[base & sel].max())]); out["drift"].append(r)
            print(f"0.05 nm / 0.2 rad, {nm} (index gap {r['idx_gap'][0]:.0f}-{r['idx_gap'][1]:.0f}): R {r['R']:.3f} ({r['n_pairs']} pairs)", flush=True)
    C.jdump(out, os.path.join(V8, "step1_ceiling.json"))


if __name__ == "__main__":
    main()
