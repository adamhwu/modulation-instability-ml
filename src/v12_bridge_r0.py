"""v12 R0 OPTIONAL: the v9 16-head bridge (8 LL^T heads on W_s0 + 8 on L1_s0, mean of the heads) on the 15,000
residual-pool cases only (no predecessors, so the bridge gets G1-G3 but no G4).

    python src/v12_bridge_r0.py        (GPU queue job)
The heads read physics statistics at 1,024 shots (as when they were trained); here every group of 8 cases gets its
own noise bank (seed 6000 + group, cases shuffled with rng 1218) so the Monte Carlo error is independent per case.
Writes the physics statistics as v6-style caches (split name 'v12R') and results_v12/cache/pred_BR.npz (U-length,
NaN outside the residual pool).
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v6_common as C6
import v9_common as C9
import v9_bridge as BR
import v12_lib as L
from v5_common import DEV

HEADS = [f"sum_seeds__W_s0__h{h}" for h in range(8)] + [f"sum_seeds__L1_s0__h{h}" for h in range(8)]


@torch.no_grad()
def phys(run, D, R):
    p = C9.cpath(run, "v12R")
    if os.path.exists(p):
        return
    model, _ = C9.load_run(run, D)
    perm = np.random.default_rng(1218).permutation(len(R))
    sd = torch.tensor(D.ds.raw["seeds"][R[perm]], dtype=torch.float32, device=DEV); ix = torch.tensor(R[perm], dtype=torch.float32, device=DEV)
    S_, M_ = [], []
    t0 = time.time()
    for g in range(0, len(R), 8):
        bank = model.draw_bank(C6.SHOTS, torch.Generator().manual_seed(6000 + g // 8))
        o = model(sd[g:g + 8], ix[g:g + 8], bank, use_ckpt=False)
        S_.append(o["spec"].float().cpu().numpy()); M_.append(o["map"].float().cpu().numpy().astype(np.float16))
        if (g // 8) % 250 == 0:
            print(f"[{run}] {g}/{len(R)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    inv = np.argsort(perm)
    tmp = p + ".tmp.npz"
    np.savez(tmp, spec=np.concatenate(S_)[inv].astype(np.float32), map=np.concatenate(M_)[inv].astype(np.float32), idx=R); os.replace(tmp, p)
    print(f"[{run}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
    del model; torch.cuda.empty_cache()


def main():
    D = C.V5Data()
    S = dict(np.load(os.path.join(L.CA, "sets.npz"))); R, U = S["R"], S["U"]
    D.idx["v12R"] = R
    for run in ("L1_s0", "W_s0"):
        phys(run, D, R)
    I, J = L.iu()
    sp = np.zeros((len(R), 82)); mp = np.zeros((len(R), len(I)))
    for h in HEADS:
        s, m = BR.predict(h, D, "v12R")
        sp += s / len(HEADS); mp += m[:, I, J] / len(HEADS)
        print("head", h, flush=True)
    jR = np.searchsorted(U, R)
    SP = np.full((len(U), 82), np.nan, np.float32); MP = np.full((len(U), len(I)), np.nan, np.float16)
    SP[jR] = sp; MP[jR] = mp.astype(np.float16)
    np.savez(os.path.join(L.CA, "pred_BR.npz"), U=U, spec=SP, mapu=MP)
    print("bridge predictions written", flush=True)


if __name__ == "__main__":
    main()
