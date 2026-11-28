"""v8: what differs between two acquisitions with the same seeds?  Spectrum difference of near-duplicate
pairs regressed on a sideways shift (s'), a level change (s) and a stretch about the pump (x s')."""
import os, sys, json, math
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
from v8_common import V8

D = C.V5Data(); rows = C8.usable_pool(D)
sd = np.asarray(D.pool["seeds"])[rows].astype(np.float64); pidx = np.asarray(D.pool["idx"])[rows].astype(np.float64)
pairs = cKDTree(sd[:, :2]).query_pairs(0.03, p=np.inf, output_type="ndarray")
cd = lambda a, b: np.minimum(np.abs(a - b) % (2 * np.pi), 2 * np.pi - np.abs(a - b) % (2 * np.pi))
dp = np.maximum(cd(sd[pairs[:, 0], 2], sd[pairs[:, 1], 2]), cd(sd[pairs[:, 0], 3], sd[pairs[:, 1], 3]))
pairs = pairs[dp < 0.15]
u = np.sort(np.unique(rows[pairs.ravel()])); lut = {r: i for i, r in enumerate(u)}
S = np.asarray(D.pool["spec"][u], dtype=np.float64)
a = S[[lut[r] for r in rows[pairs[:, 0]]]]; b = S[[lut[r] for r in rows[pairs[:, 1]]]]
d = a - b; m = 0.5 * (a + b); g = np.gradient(m, axis=1); far = (81 - np.arange(82)) / 81.0
print("pairs", len(pairs), "| RMS spectrum difference", np.sqrt((d ** 2).mean()).round(4), "| RMS seed-specific spectrum", np.sqrt(((m - m.mean(0)) ** 2).mean()).round(4))
def r2(feats):
    num = den = 0.0; co = []
    for k in range(len(d)):
        Xk = np.stack([f[k] for f in feats], 1); c, *_ = np.linalg.lstsq(Xk, d[k], rcond=None)
        num += ((d[k] - Xk @ c) ** 2).sum(); den += (d[k] ** 2).sum(); co.append(c)
    return 1 - num / den, np.array(co)
for nm, feats in (("level change only", [m]), ("sideways shift only", [g]), ("shift + level", [g, m]), ("shift + level + stretch", [g, m, g * far[None]]), ("level + smooth tilt (level x distance)", [m, m * far[None]])):
    R, co = r2(feats)
    print(f"{nm:40s}: explains {100 * R:5.1f}% of the difference | typical coefficients (RMS): " + " ".join(f"{v:.3f}" for v in np.sqrt((co ** 2).mean(0))))
