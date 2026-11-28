"""v8: how much of the jitter-term structure is determined by the seeds?
For near-duplicate pairs (same seeds and phases, different acquisition) predict a case's map with the
jitter formula fed by (a) its own measured spectrum, (b) the PARTNER's measured spectrum (the best any
seeds-only spectrum prediction could be), and compare with (c) the partner's measured map."""
import os, sys, json, math
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
from v8_common import V8, OFF

D = C.V5Data(); rows = C8.usable_pool(D)
sd = np.asarray(D.pool["seeds"])[rows].astype(np.float64); pidx = np.asarray(D.pool["idx"])[rows].astype(np.float64)
mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64); mur = 2 * mu - 1
pairs = cKDTree(sd[:, :2]).query_pairs(0.05, p=np.inf, output_type="ndarray")
cd = lambda a, b: np.minimum(np.abs(a - b) % (2 * np.pi), 2 * np.pi - np.abs(a - b) % (2 * np.pi))
dp = np.maximum(cd(sd[pairs[:, 0], 2], sd[pairs[:, 1], 2]), cd(sd[pairs[:, 0], 3], sd[pairs[:, 1], 3]))
pairs = pairs[dp < 0.2]; gap = np.abs(pidx[pairs[:, 0]] - pidx[pairs[:, 1]])
print("pairs", len(pairs))
u_rows = np.sort(np.unique(rows[pairs.ravel()])); lut = {r: i for i, r in enumerate(u_rows)}
S = np.asarray(D.pool["spec"][u_rows], dtype=np.float64); M = (np.asarray(D.pool["r"][u_rows], dtype=np.float64) + 1) / 2
ia = np.array([lut[r] for r in rows[pairs[:, 0]]]); ib = np.array([lut[r] for r in rows[pairs[:, 1]]])

def formula(Sx, t=3.0, s0=0.03):
    u = t * np.gradient(Sx, axis=1) / (Sx + s0); v = 1 + u ** 2
    return ((mur[None] + u[:, :, None] * u[:, None, :]) / np.sqrt(v[:, :, None] * v[:, None, :]) + 1) / 2
out = {}
for nm, sel in (("all pairs", np.ones(len(pairs), bool)), ("pairs within 3,000 cases in time", gap < 3000), ("pairs more than 20,000 cases apart", gap > 20000)):
    k = np.nonzero(sel)[0]
    Xa = M[ia[k]]
    own = C8.decomp(formula(S[ia[k]]), Xa, mu); par = C8.decomp(formula(S[ib[k]]), Xa, mu); pm = C8.decomp(M[ib[k]], Xa, mu)
    best = max((C8.decomp(0.5 * (formula(S[ib[k]], t) + M[ib[k]]), Xa, mu)["corr"], t) for t in (2.0, 3.0, 4.0))
    out[nm] = dict(n=int(len(k)), own_spectrum=own["corr"], partner_spectrum=par["corr"], partner_map=pm["corr"])
    print(f"{nm:36s} ({len(k):4d}): jitter formula with own spectrum {own['corr']:+.3f} | with the partner's spectrum {par['corr']:+.3f} | partner's map itself {pm['corr']:+.3f}")
C.jdump(out, os.path.join(V8, "jitter_seeds_only.json"))
