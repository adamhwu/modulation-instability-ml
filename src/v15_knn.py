"""v15 cross-fitted k-NN head for tasks 1-2 (2-seed or 4-seed bridge), seeds only.

    python src/v15_knn.py --exp 2 --budget R6k --base BR --cv BRcv --runs W_s0 L1_s0        (GPU queue job, short)
Residual bank: for every case of the rung, measured - bridge, where the bridge heads were trained WITHOUT that case's
fold (v15_bridge.py --fold), so the residuals are out-of-sample.  Query: the k nearest bank cases in seed space
(ranked wavelengths / sigma_lam and w x (cos, sin) of each absolute phase), kernel-weighted mean of their residuals,
times a shrink factor alpha, added to the full bridge prediction.  sigma_lam, w, k and alpha are chosen on VAL1k
(spectrum and map separately) from a small grid.  No index, no measured input of the query case.
"""
import os, sys, json, argparse, itertools
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v15_common as U
import v15_bridge as BR
from v5_common import DEV

KD = os.path.join(U.V15, "knn"); os.makedirs(KD, exist_ok=True)
GRID = dict(sig=(0.05, 0.1, 0.2), w=(0.25, 0.5, 1.0), k=(8, 16, 32, 64), alpha=(0.25, 0.5, 0.75, 1.0))


def canon_feats(seeds, ns):
    sd = np.asarray(seeds, dtype=np.float64); o = np.argsort(sd[:, :ns], 1)
    lam = np.take_along_axis(sd[:, :ns], o, 1); ph = np.take_along_axis(sd[:, ns:2 * ns], o, 1)
    return torch.as_tensor(lam, dtype=torch.float32, device=DEV), torch.as_tensor(ph, dtype=torch.float32, device=DEV)


def dists(q, t, ns):
    (ql, qp), (tl, tp) = canon_feats(q, ns), canon_feats(t, ns)
    dl = ((ql[:, None, :] - tl[None, :, :]) ** 2).sum(-1)
    dp = (2 - 2 * torch.cos(qp[:, None, :] - tp[None, :, :])).sum(-1)
    return dl, dp


def weights(dl, dp, sig, w, k, exclude_self=False):
    D = dl / sig ** 2 + w ** 2 * dp
    if exclude_self:
        D = D + torch.eye(D.shape[0], device=DEV) * 1e9
    dk, ik = torch.topk(D, k, dim=1, largest=False)
    wk = torch.exp(-dk / (dk[:, -1:] + 1e-9) * 2.0)                       # kernel width tied to the k-th neighbour
    wk = wk / wk.sum(1, keepdim=True)
    Wm = torch.zeros_like(D); Wm.scatter_(1, ik, wk)
    return Wm


def oof_bank(E, a):
    """Out-of-fold bridge predictions of every case of the rung -> residual bank (spec (n,82), map (n,6724) float32 GPU)."""
    lab = E.labels(a["budget"]); n = len(lab["idx"])
    S = np.zeros((n, 82), np.float32); M = np.zeros((n, 82, 82), np.float32); cnt = np.zeros(n)
    for f in range(a["nfold"]):
        for run in a["runs"]:
            for h in a["cv_heads"]:
                p = os.path.join(BR.BD, f"{a['cv']}{a['exp']}_{a['budget']}_f{f}__{run}__h{h}_oof.npz")
                z = np.load(p); pos = z["pos"]; S[pos] += z["spec"]; M[pos] += z["map"].astype(np.float32); cnt[pos] += 1; z.close()
    assert cnt.min() > 0 and cnt.min() == cnt.max(), (cnt.min(), cnt.max())
    S /= cnt[:, None]; M /= cnt[:, None, None]
    rs = torch.as_tensor(lab["spec"] - S, dtype=torch.float32, device=DEV)
    rm = torch.as_tensor((lab["map"] - M).reshape(n, -1), dtype=torch.float32, device=DEV)
    return lab["seeds"], rs, rm, dict(oof_T1=U.c1_spec(E, S, lab["spec"]), oof_T2=U.c1_map(E, M, lab["map"]))


def fit(a):
    E = U.Exp(a["exp"])
    seeds_tr, rs, rm, info = oof_bank(E, a)
    va = E.labels("val")
    ab = dict(tag=a["base"], exp=a["exp"], budget=a["budget"], runs=a["runs"], heads=a["base_heads"], fold=None)
    mem = BR.members(ab); S, M = 0.0, 0.0
    for run, h in mem:
        z = np.load(os.path.join(BR.BD, BR.name(ab, run, h) + "_val.npz")); S = S + z["spec"]; M = M + z["map"].astype(np.float32); z.close()
    S /= len(mem); M /= len(mem)
    St, Mt = torch.as_tensor(S, device=DEV), torch.as_tensor(M, device=DEV).reshape(len(M), -1)
    ts = torch.as_tensor(va["spec"], dtype=torch.float32, device=DEV); tm = torch.as_tensor(va["map"], device=DEV).reshape(len(M), -1)
    c_s = lambda p: 100 * float(torch.sqrt(((p - ts) ** 2).mean(1)).mean()) * E.f1()
    c_m = lambda p: 100 * float(torch.sqrt(((p - tm) ** 2).mean(1)).mean())
    base = dict(T1=c_s(St), T2=c_m(Mt))
    dl, dp = dists(va["seeds"], seeds_tr, E.ns)
    best = dict(T1=(base["T1"], None), T2=(base["T2"], None)); table = []
    for sig, w, k in itertools.product(GRID["sig"], GRID["w"], GRID["k"]):
        Wm = weights(dl, dp, sig, w, k); ds_, dm_ = Wm @ rs, Wm @ rm
        for al in GRID["alpha"]:
            v1, v2 = c_s(St + al * ds_), c_m((Mt + al * dm_).clamp(0, 1))
            table.append((sig, w, k, al, v1, v2))
            if v1 < best["T1"][0]:
                best["T1"] = (v1, dict(sig=sig, w=w, k=k, alpha=al))
            if v2 < best["T2"][0]:
                best["T2"] = (v2, dict(sig=sig, w=w, k=k, alpha=al))
    out = dict(a=a, base_val=base, knn_val=dict(T1=best["T1"][0], T2=best["T2"][0]), hp=dict(T1=best["T1"][1], T2=best["T2"][1]), n_bank=int(rs.shape[0]), **info)
    U.jdump(out, os.path.join(KD, f"knn{a['exp']}_{a['budget']}_{a['base']}.json"))
    print(json.dumps({k: out[k] for k in ("base_val", "knn_val", "hp", "oof_T1", "oof_T2")}, indent=1), flush=True)
    # store the val prediction of the k-NN corrected model
    hp = out["hp"]; res = {}
    for t, R, P0 in (("T1", rs, St), ("T2", rm, Mt)):
        if hp[t] is None:
            res[t] = P0.cpu().numpy(); continue
        Wm = weights(dl, dp, hp[t]["sig"], hp[t]["w"], hp[t]["k"]); res[t] = (P0 + hp[t]["alpha"] * (Wm @ R)).cpu().numpy()
    np.savez(os.path.join(KD, f"knn{a['exp']}_{a['budget']}_{a['base']}_val.npz"), spec=res["T1"], map=np.clip(res["T2"], 0, 1).reshape(-1, 82, 82).astype(np.float16))


def apply(E, cfg_path, seeds_q, ps, pm):
    """Add the k-NN correction (hyper-parameters from the stored json) to bridge predictions ps (n,82), pm (n,82,82)."""
    cfg = json.load(open(cfg_path, encoding="utf-8")); a = cfg["a"]
    seeds_tr, rs, rm, _ = oof_bank(E, a)
    out_s, out_m = np.array(ps, dtype=np.float32), np.array(pm, dtype=np.float32)
    for i in range(0, len(seeds_q), 500):
        dl, dp = dists(seeds_q[i:i + 500], seeds_tr, E.ns)
        for t, R in (("T1", rs), ("T2", rm)):
            hp = cfg["hp"][t]
            if hp is None:
                continue
            d = (hp["alpha"] * (weights(dl, dp, hp["sig"], hp["w"], hp["k"]) @ R)).cpu().numpy()
            if t == "T1":
                out_s[i:i + 500] += d
            else:
                out_m[i:i + 500] = np.clip(out_m[i:i + 500] + d.reshape(-1, 82, 82), 0, 1)
    return out_s, out_m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--budget", default="R6k"); ap.add_argument("--base", default="BR"); ap.add_argument("--cv", default="BRcv")
    ap.add_argument("--runs", nargs="+", default=["W_s0", "L1_s0"]); ap.add_argument("--cv-heads", type=int, nargs="+", default=[0, 1]); ap.add_argument("--base-heads", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--nfold", type=int, default=4)
    fit(vars(ap.parse_args()))
