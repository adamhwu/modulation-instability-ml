"""v8: how much of the non-repeatable part of spectra and maps is drift in time?
Pairs of usable pool cases with nearly the same seeds (0.1 nm, 0.4 rad), binned by the gap in case index
(the acquisition order; ~3.5 s per case)."""
import os, sys, json, math
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
from v8_common import V8, OFF

D = C.V5Data(); rows = C8.usable_pool(D)
sd = np.asarray(D.pool["seeds"])[rows].astype(np.float64); pidx = np.asarray(D.pool["idx"])[rows].astype(np.float64)
mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64)[OFF]; ms = np.asarray(D.train_mean("train")["spec"], dtype=np.float64)
pairs = cKDTree(sd[:, :2]).query_pairs(0.1, p=np.inf, output_type="ndarray")
cd = lambda a, b: np.minimum(np.abs(a - b) % (2 * np.pi), 2 * np.pi - np.abs(a - b) % (2 * np.pi))
dp = np.maximum(cd(sd[pairs[:, 0], 2], sd[pairs[:, 1], 2]), cd(sd[pairs[:, 0], 3], sd[pairs[:, 1], 3]))
pairs = pairs[dp < 0.4]; gap = np.abs(pidx[pairs[:, 0]] - pidx[pairs[:, 1]])
print("pairs", len(pairs))
rng = np.random.default_rng(0); out = []
edges = [0, 100, 300, 1000, 3000, 10000, 30000, 60000]
for lo, hi in zip(edges[:-1], edges[1:]):
    k = np.nonzero((gap >= lo) & (gap < hi))[0]
    if len(k) > 1200:
        k = rng.choice(k, 1200, replace=False)
    if len(k) < 15:
        continue
    A = np.asarray(D.pool["spec"][np.sort(np.unique(rows[pairs[k].ravel()]))], dtype=np.float64)
    u = np.sort(np.unique(rows[pairs[k].ravel()])); lut = {r: i for i, r in enumerate(u)}
    a = A[[lut[r] for r in rows[pairs[k, 0]]]] - ms; b = A[[lut[r] for r in rows[pairs[k, 1]]]] - ms
    Rs = C8.pcorr(a, b); Rg = C8.pcorr(np.gradient(a, axis=1), np.gradient(b, axis=1))
    M = (np.asarray(D.pool["r"][u], dtype=np.float64) + 1) / 2
    ma = M[[lut[r] for r in rows[pairs[k, 0]]]][:, OFF] - mu; mb = M[[lut[r] for r in rows[pairs[k, 1]]]][:, OFF] - mu
    Rm = C8.pcorr(ma, mb)
    # level difference of the two spectra (a proxy for a power change between the two measurements)
    lev = float(np.median(np.abs(np.log((a + ms).clip(1e-3).sum(1) / (b + ms).clip(1e-3).sum(1)))))
    out.append(dict(gap=[lo, hi], n=int(len(k)), R_spec=Rs, R_slope=Rg, R_map=Rm, median_abs_log_level_ratio=lev))
    print(f"index gap {lo:6d}-{hi:6d} (~{lo * 3.5 / 60:6.0f}-{hi * 3.5 / 60:6.0f} min): {len(k):5d} pairs | spectrum R {Rs:.3f}  slope R {Rg:.3f}  map R {Rm:.3f} | spectrum level differs by {100 * lev:.1f}% (median)")
C.jdump(out, os.path.join(V8, "drift_pairs.json"))
