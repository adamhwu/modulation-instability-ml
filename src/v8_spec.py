"""v8: how good are the predicted SPECTRA in the part that feeds the jitter mechanism (fine structure, slopes)?
Reliability of the measured seed-specific spectrum (near-duplicate pairs) and pattern correlations of the
predicted spectra with the measurement on the 70 val cases, for the spectrum itself and for its slope."""
import os, sys, json, math
import numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8, v5_ref as R
from v8_common import V8, DEV

D = C.V5Data(); va = D.arrays("val_nb"); vt = D.torch("val_nb")
ms = np.asarray(D.train_mean("train")["spec"], dtype=np.float64)
rows = C8.usable_pool(D); sd = np.asarray(D.pool["seeds"])[rows].astype(np.float64)
pairs = cKDTree(sd[:, :2]).query_pairs(0.05, p=np.inf, output_type="ndarray")
cd = lambda a, b: np.minimum(np.abs(a - b) % (2 * np.pi), 2 * np.pi - np.abs(a - b) % (2 * np.pi))
dp = np.maximum(cd(sd[pairs[:, 0], 2], sd[pairs[:, 1], 2]), cd(sd[pairs[:, 0], 3], sd[pairs[:, 1], 3]))
out = {}
for nm, sel in (("same seeds and phases (0.05 nm, 0.2 rad)", dp < 0.2), ("same wavelengths, any phases", dp < 4)):
    k = np.nonzero(sel)[0]; k = np.random.default_rng(0).choice(k, min(3000, len(k)), replace=False)
    A = np.asarray(D.pool["spec"][np.sort(np.unique(rows[pairs[k].ravel()]))], dtype=np.float64)
    lut = {r: i for i, r in enumerate(np.sort(np.unique(rows[pairs[k].ravel()])))}
    a = A[[lut[r] for r in rows[pairs[k, 0]]]]; b = A[[lut[r] for r in rows[pairs[k, 1]]]]
    R0 = C8.pcorr(a - ms, b - ms); R1 = C8.pcorr(np.gradient(a - ms, axis=1), np.gradient(b - ms, axis=1))
    out[nm] = dict(spectrum=R0, slope=R1)
    print(f"measured vs measured, {nm}: seed-specific spectrum R = {R0:.3f} (ceiling corr {math.sqrt(R0):.3f}); its slope R = {R1:.3f} (ceiling corr {math.sqrt(max(R1, 0)):.3f})")
ck = torch.load(os.path.join(C.CK5, "ref_llt_s0.pt"), map_location=DEV, weights_only=False)
net = R.build(False, D.torch("train")); net.load_state_dict(ck["state"]); net.eval()
with torch.no_grad():
    ls, _ = net(R.make_x(vt["seeds"], vt["idx"], ck["mu"].to(DEV), ck["sd"].to(DEV)))
z = np.load(os.path.join(V8, "val_variants.npz"))
X = va["spec"].astype(np.float64)
for nm, S in (("LLT", ls.cpu().numpy().astype(np.float64)), ("physics BASE", z["base|+0|spec"].astype(np.float64)), ("physics, noise -10 dB", z["base|-10|spec"].astype(np.float64)), ("plain physics", z["plain|+0|spec"].astype(np.float64))):
    c0 = C8.pcorr(S - ms, X - ms); c1 = C8.pcorr(np.gradient(S - ms, axis=1), np.gradient(X - ms, axis=1))
    c2 = C8.pcorr(np.gradient(S, axis=1), np.gradient(X, axis=1))
    sz = math.sqrt(((S - ms) ** 2).sum() / ((X - ms) ** 2).sum())
    out[nm] = dict(spectrum=c0, slope=c1, size=sz)
    print(f"{nm:22s} vs measured (val): seed-specific spectrum corr {c0:+.3f} (size {sz:.2f}); its slope corr {c1:+.3f}; full slope corr {c2:+.3f}; RMSE {np.sqrt(((S - X) ** 2).mean()):.4f}")
C.jdump(out, os.path.join(V8, "spec_structure.json"))
