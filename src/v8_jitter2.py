"""v8: the jitter formula on the 70 val cases with different spectra as input, and shift vs stretch."""
import os, sys, json, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8, v5_ref as R
from v8_common import V8, OFF, DEV

D = C.V5Data(); va = D.arrays("val_nb"); vt = D.torch("val_nb")
mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64); mur = 2 * mu - 1
ck = torch.load(os.path.join(C.CK5, "ref_llt_s0.pt"), map_location=DEV, weights_only=False)
net = R.build(False, D.torch("train")); net.load_state_dict(ck["state"]); net.eval()
with torch.no_grad():
    ls, lm = net(R.make_x(vt["seeds"], vt["idx"], ck["mu"].to(DEV), ck["sd"].to(DEV)))
ls, lm = ls.cpu().numpy().astype(np.float64), lm.cpu().numpy().astype(np.float64)
z = np.load(os.path.join(V8, "val_variants.npz"))
specs = {"measured spectrum": va["spec"].astype(np.float64), "LLT-predicted spectrum": ls, "physics-predicted spectrum (BASE)": z["base|+0|spec"].astype(np.float64)}
X = va["map"].astype(np.float64)
far = (81 - np.arange(82)) / 81.0

def pred(S, t, t2=0.0, s0=0.03, base=mur):
    d = np.gradient(S, axis=1) / (S + s0)
    u, w = t * d, t2 * d * far[None]
    num = base[None] + u[:, :, None] * u[:, None, :] + w[:, :, None] * w[:, None, :]
    v = 1 + u ** 2 + w ** 2
    return (num / np.sqrt(v[:, :, None] * v[:, None, :]) + 1) / 2

def rm(P):
    return float(np.sqrt(((P - X) ** 2).mean()))
print(f"reference: train-mean map RMSE {rm(np.broadcast_to(mu, X.shape)):.4f} | LLT map RMSE {rm(lm):.4f}, pattern corr {C8.decomp(lm, X, mu)['corr']:+.3f}")
for nm, S in specs.items():
    best = None
    for t in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        for t2 in (0.0, 2.0, 4.0):
            P = pred(S, t, t2); d = C8.decomp(P, X, mu)
            if best is None or rm(P) < best[0]:
                best = (rm(P), t, t2, d)
    P0 = pred(S, 3.0); d0 = C8.decomp(P0, X, mu)
    print(f"{nm:34s} shift only t=3: corr {d0['corr']:+.3f} size {d0['size']:.2f} map RMSE {rm(P0):.4f} | best (t={best[1]}, stretch={best[2]}): corr {best[3]['corr']:+.3f} map RMSE {best[0]:.4f}")
# LL^T map as the baseline correlation, plus the jitter term from each spectrum (simple blend check)
for nm, S in specs.items():
    for w in (0.25, 0.5):
        P = (1 - w) * lm + w * pred(S, 3.0)
        print(f"   blend {1 - w:.2f} LLT map + {w:.2f} jitter({nm}): map RMSE {rm(P):.4f} corr {C8.decomp(P, X, mu)['corr']:+.3f}")
