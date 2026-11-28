"""v8: recover the drift state of the experiment from training cases close in time.
1. residual = measured mean spectrum - seeds-only prediction (plain LL^T, seed 0) on the 2,989 training cases
2. PCA of the residuals -> K drift modes; how correlated are their scores between training cases close in time?
3. g_k(n) = kernel-smoothed score at case index n using TRAINING cases only (leave-one-out for the training
   cases themselves) -> features for any case from its index alone.  Saved to results_v8/tfeat.npz."""
import os, sys, json, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
from v8_common import V8, DEV
import v8_llt_jit as LJ
from v4_p1 import mean_init

D = C.V5Data(); tr, va = D.torch("train"), D.torch("val_nb")
ck = torch.load(os.path.join(V8, "llt_jit", "plain_s0.pt"), map_location=DEV, weights_only=False)
L0, s0 = mean_init(tr, 82)
net = LJ.Sym(LJ.LLTJ(6, 82, L0, s0, "plain"), False).to(DEV); net.load_state_dict(ck["state"]); net.eval()
mu, sd = ck["mu"].to(DEV), ck["sd"].to(DEV)
with torch.no_grad():
    ptr = net(LJ.make_x(tr["seeds"], tr["idx"], mu, sd))[0]; pva = net(LJ.make_x(va["seeds"], va["idx"], mu, sd))[0]
Rtr = (tr["spec"] - ptr).cpu().numpy().astype(np.float64); Rva = (va["spec"] - pva).cpu().numpy().astype(np.float64)
ntr, nva = tr["idx"].cpu().numpy().astype(np.float64), va["idx"].cpu().numpy().astype(np.float64)
m0 = Rtr.mean(0); U, S, Vt = np.linalg.svd(Rtr - m0, full_matrices=False)
K = 6
ev = S ** 2 / (S ** 2).sum(); print("variance share of the first modes of the spectrum residual:", ev[:K].round(3), "sum", ev[:K].sum().round(3))
A = (Rtr - m0) @ Vt[:K].T; Ava = (Rva - m0) @ Vt[:K].T
o = np.argsort(ntr); print("median index gap between consecutive training cases:", float(np.median(np.diff(ntr[o]))))
print("correlation of a mode's score between training cases adjacent in time:", [round(float(np.corrcoef(A[o][:-1, k], A[o][1:, k])[0, 1]), 3) for k in range(K)])
dn = np.abs(ntr[:, None] - ntr[None, :])
best = {}
for h in (15, 30, 60, 120, 250, 500, 1000, 3000):
    W = np.exp(-0.5 * (dn / h) ** 2); np.fill_diagonal(W, 0.0)
    G = (W @ A) / np.maximum(W.sum(1, keepdims=True), 1e-12)
    r2 = 1 - ((A - G) ** 2).sum(0) / (A ** 2).sum(0)
    print(f"kernel width {h:5d} cases: leave-one-out R2 per mode {r2.round(3)}")
    for k in range(K):
        if k not in best or r2[k] > best[k][0]:
            best[k] = (float(r2[k]), h)
hs = [best[k][1] for k in range(K)]
print("best width per mode:", hs, "R2:", [round(best[k][0], 3) for k in range(K)])
Gtr = np.zeros_like(A); Gva = np.zeros_like(Ava)
for k in range(K):
    W = np.exp(-0.5 * (dn / hs[k]) ** 2); np.fill_diagonal(W, 0.0)
    Gtr[:, k] = (W @ A[:, k]) / np.maximum(W.sum(1), 1e-12)
    Wv = np.exp(-0.5 * (np.abs(nva[:, None] - ntr[None, :]) / hs[k]) ** 2)
    Gva[:, k] = (Wv @ A[:, k]) / np.maximum(Wv.sum(1), 1e-12)
r2v = 1 - ((Ava - Gva) ** 2).sum(0) / (Ava ** 2).sum(0)
print("val: R2 of the val cases' own residual scores predicted from training cases near in time:", r2v.round(3))
# how much of the val spectrum residual does this explain?
rec = Gva @ Vt[:K] + m0
print(f"val spectrum RMSE: seeds-only {np.sqrt((Rva ** 2).mean()):.4f} -> with the time-local drift correction {np.sqrt(((Rva - rec) ** 2).mean()):.4f} (oracle with the case's own scores: {np.sqrt(((Rva - (Ava @ Vt[:K] + m0)) ** 2).mean()):.4f})")
sc = Gtr.std(0)
np.savez(os.path.join(V8, "tfeat.npz"), train=Gtr / sc, val=Gva / sc, modes=Vt[:K], mean=m0, widths=np.array(hs), scale=sc, train_idx=ntr, val_idx=nva, train_scores=A)
C.jdump(dict(var_share=ev[:K].tolist(), widths=hs, loo_r2=[best[k][0] for k in range(K)], val_r2=r2v.tolist()), os.path.join(V8, "drift_modes.json"))
