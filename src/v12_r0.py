"""v12 R0: frozen base-model predictions on the residual pool, its predecessors in acquisition order, and the
(label-free) test / band-set inputs; measured targets for the unlocked cases.

    python src/v12_r0.py                (GPU job; resumable in parts)
Residual pool R: 15,000 non-band cases drawn (rng 1212) from the usable pool minus the 2,989 training cases
(usable = non-band, not val, not test, not band set).  The base models never saw them.
U = R + the 5 predecessors (case index n-1 ... n-5) of every R case + test + its 5 predecessors + band set.
Base models (frozen, best-on-val states):
  L1   v9 physics L1_s0, 512 shots      S3   v10 S3_s0, 512 shots      LLT  v5 LL^T reference, mean of 3 seeds
Physics shots: cases are shuffled (rng 1213) into groups of 8 and every group gets its own noise bank (seed 5000 +
group), so the Monte Carlo error is independent between cases (a shared bank would make it a deterministic, partly
seed-learnable function of the inputs).  Sampling variance: 2,000 R cases predicted again with independent banks.
Targets: measured spectra / maps of U except test and band-set cases (locked; NaN).  Maps stored as the upper
triangle of the off-diagonal mask (|i - j| > 4), (r + 1) / 2 units, float16.
"""
import os, sys, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
import v8_common as C8
import v9_common as C9
import v10_model as M
import v5_ref as R
from v4_common import offdiag_mask
from v5_common import DEV, ROOT

V12 = os.path.join(ROOT, "results_v12"); CA = os.path.join(V12, "cache")
os.makedirs(CA, exist_ok=True)
IU = np.nonzero(np.triu(offdiag_mask(), 1))
N_R, NPRED, SHOTS, GB, PART = 15000, 5, 512, 8, 4000


def sets(D):
    p = os.path.join(CA, "sets.npz")
    if os.path.exists(p):
        return dict(np.load(p))
    rows = C8.usable_pool(D)
    pidx = np.asarray(D.pool["idx"])[rows]
    assert not np.isin(pidx, D.idx["val_nb"]).any()
    cand = np.setdiff1d(pidx, D.idx["train"])
    Rr = np.sort(np.random.default_rng(1212).choice(cand, N_R, replace=False))
    te, bd = np.sort(D.idx["test"]), np.sort(D.idx["band"])
    pr = lambda a: np.concatenate([a - k for k in range(1, NPRED + 1)])
    U = np.unique(np.concatenate([Rr, pr(Rr), te, pr(te), bd]))
    U = U[U >= 0]
    locked = np.isin(U, np.concatenate([te, bd]))
    out = dict(R=Rr, U=U, test=te, band=bd, locked=locked, n_candidates=np.array(len(cand)))
    np.savez(p, **out)
    return out


def targets(D, S):
    p = os.path.join(CA, "targets.npz")
    if os.path.exists(p):
        return
    U, lk = S["U"], S["locked"]
    spec = (D.ds.raw["spec"][U] / D.ds.spec_norm).astype(np.float32); spec[lk] = np.nan
    mp = np.full((len(U), len(IU[0])), np.nan, np.float16)
    pos = D._pos; sel = D._sel
    for j, n in enumerate(U):
        if lk[j]:
            continue
        n = int(n)
        if n in pos:
            r = np.asarray(D.pool["r"][pos[n]], dtype=np.float32)
        elif n in sel and n not in set(D.idx["test"].tolist()):
            r = D.ds.raw["maps"][sel[n]].astype(np.float32)
        else:
            continue
        mp[j] = ((r[IU] + 1) / 2).astype(np.float16)
    np.savez(p, U=U, spec=spec, mapu=mp, seeds=D.ds.raw["seeds"][U].astype(np.float64))
    print(f"targets: {len(U)} cases, {np.isfinite(spec[:, 0]).sum()} unlocked spectra, {np.isfinite(mp[:, 0].astype(np.float32)).sum()} maps", flush=True)


@torch.no_grad()
def phys_predict(model, seeds, idx, seed0):
    S_, M_ = [], []
    for g in range(0, len(seeds), GB):
        bank = model.draw_bank(SHOTS, torch.Generator().manual_seed(seed0 + g // GB))
        o = model(seeds[g:g + GB], idx[g:g + GB], bank, use_ckpt=False)
        S_.append(o["spec"].float().cpu().numpy()); M_.append(o["map"].float().cpu().numpy()[:, IU[0], IU[1]])
    return np.concatenate(S_), np.concatenate(M_)


def load_phys(name, D):
    if name == "L1":
        m, _ = C9.load_run("L1_s0", D); return m
    V10 = os.path.join(ROOT, "results_v10")
    fin = json.load(open(os.path.join(V10, "runs", "S3_s0", "final.json"), encoding="utf-8"))
    m = M.build(D, fin["spec"], fin["init"], fin["src"])
    m.load_state_dict(torch.load(os.path.join(V10, "checkpoints", "S3_s0_best.pt"), map_location=DEV, weights_only=False)["model"]); m.eval()
    return m


def run_phys(name, D, S):
    out = os.path.join(CA, f"pred_{name}.npz")
    if os.path.exists(out):
        return
    U = S["U"]
    perm = np.random.default_rng(1213).permutation(len(U))
    sd = torch.tensor(D.ds.raw["seeds"][U[perm]], dtype=torch.float32, device=DEV); ix = torch.tensor(U[perm], dtype=torch.float32, device=DEV)
    model = load_phys(name, D)
    t0 = time.time()
    for k, a in enumerate(range(0, len(U), PART)):
        pp = os.path.join(CA, f"pred_{name}_part{k}.npz")
        if os.path.exists(pp):
            continue
        s_, m_ = phys_predict(model, sd[a:a + PART], ix[a:a + PART], 5000 + a // GB)
        np.savez(pp, spec=s_, mapu=m_.astype(np.float16))
        print(f"[{name}] part {k}: cases {a}-{a + len(s_)} of {len(U)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    sps, mps = [], []
    for k in range((len(U) + PART - 1) // PART):
        with np.load(os.path.join(CA, f"pred_{name}_part{k}.npz")) as p:          # closed again (Windows keeps open files locked)
            sps.append(p["spec"]); mps.append(p["mapu"])
    sp = np.concatenate(sps); mp = np.concatenate(mps)
    inv = np.argsort(perm)
    # Monte Carlo repeat on 2,000 residual-pool cases, independent banks
    rr = np.sort(np.random.default_rng(1214).choice(S["R"], 2000, replace=False))
    j = np.searchsorted(U, rr)
    s2, m2 = phys_predict(model, torch.tensor(D.ds.raw["seeds"][rr], dtype=torch.float32, device=DEV), torch.tensor(rr, dtype=torch.float32, device=DEV), 900000)
    np.savez(out, U=U, spec=sp[inv], mapu=mp[inv], mc_idx=rr, mc_spec=s2, mc_mapu=m2.astype(np.float16), minutes=np.array((time.time() - t0) / 60))
    for k in range((len(U) + PART - 1) // PART):
        try:
            os.remove(os.path.join(CA, f"pred_{name}_part{k}.npz"))
        except OSError:
            pass
    print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
    del model; torch.cuda.empty_cache()


def run_llt(D, S):
    out = os.path.join(CA, "pred_LLT.npz")
    if os.path.exists(out):
        return
    U = S["U"]
    sd = torch.tensor(D.ds.raw["seeds"][U], dtype=torch.float32, device=DEV); ix = torch.tensor(U, dtype=torch.float32, device=DEV)
    tr = D.torch("train")
    SP, MP = 0, 0
    for s in range(3):
        ck = torch.load(os.path.join(C.CK5, f"ref_llt_s{s}.pt"), map_location=DEV, weights_only=False)
        net = R.build(False, tr); net.load_state_dict(ck["state"]); net.eval()
        ss, mm = [], []
        with torch.no_grad():
            for a in range(0, len(U), 2048):
                p_, q_ = net(R.make_x(sd[a:a + 2048], ix[a:a + 2048], ck["mu"].to(DEV), ck["sd"].to(DEV)))
                ss.append(p_.cpu().numpy()); mm.append(q_.cpu().numpy()[:, IU[0], IU[1]])
        SP = SP + np.concatenate(ss) / 3; MP = MP + np.concatenate(mm) / 3
    np.savez(out, U=U, spec=SP.astype(np.float32), mapu=MP.astype(np.float16))
    print("[LLT] done", flush=True)


def main():
    D = C.V5Data()
    S = sets(D)
    print(f"residual pool {len(S['R'])} of {int(S['n_candidates'])} candidates; U = {len(S['U'])} cases ({int(S['locked'].sum())} locked)", flush=True)
    targets(D, S)
    run_llt(D, S)
    run_phys("S3", D, S)
    run_phys("L1", D, S)


if __name__ == "__main__":
    main()
