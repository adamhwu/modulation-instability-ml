"""v13 physics library for the inverse tasks (agent reconstruction of the truncated brief's B3a 'physics diagnostic').

    python src/v13_library.py build      (GPU queue job: bridge predictions at the library seeds)
    python src/v13_library.py choose     (choose k on the training cases; no held-out labels)
Library = the v9 16-head bridge (8 heads on W_s0 + 8 on L1_s0, averaged) evaluated at the SEED SETTINGS of the 2,989
training cases and of the 15,000 v12 residual-pool cases (17,989 entries).  Only seeds go in: no measured spectrum or
map of a library case is used, so the library carries no labels beyond the bridge's own 2,989 training cases.
Inversion by nearest library entries:
  map -> seeds (T5, T6) and map -> spectrum (T4a): Euclidean distance between the measured map and the bridge maps
     (3,321 strict-upper values of (rho+1)/2); wavelengths = mean of the k nearest (wavelength-ranked, normalised),
     phase difference = circular mean; spectrum = mean bridge spectrum of the k nearest.
  spectrum -> map (T3a): distance after a least-squares gain per entry (the acquisition gain), map = mean bridge map.
k is chosen on the 2,989 training cases' own measured inputs, with the training entries removed from the library
(no self-matches), from {1, 2, 5, 10, 20, 50, 100}.
"""
import os, sys, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
from v5_common import DEV

LIB = os.path.join(V.CA13, "library.npz")
KS = (1, 2, 5, 10, 20, 50, 100)
IU = np.triu_indices(82, 1)
BR_HEADS = [f"sum_seeds__W_s0__h{h}" for h in range(8)] + [f"sum_seeds__L1_s0__h{h}" for h in range(8)]


def build():
    import v9_bridge as BR
    D = V.get_data()
    S12 = dict(np.load(os.path.join(V.ROOT, "results_v12", "cache", "sets.npz")))
    D.idx["v12R"] = S12["R"]
    parts = []
    for split in ("train", "v12R"):
        sp = np.zeros((len(D.idx[split]), 82)); mp = np.zeros((len(D.idx[split]), len(IU[0])))
        for h in BR_HEADS:
            s, m = BR.predict(h, D, split)
            sp += s / len(BR_HEADS); mp += m[:, IU[0], IU[1]] / len(BR_HEADS)
        parts.append((D.idx[split], sp, mp)); print(split, "done", flush=True)
    idx = np.concatenate([p[0] for p in parts])
    seeds = np.asarray(D.ds.raw["seeds"][idx], dtype=np.float64)
    lam, dphi = V.seed_targets(D, seeds)
    np.savez(LIB, idx=idx, is_train=np.r_[np.ones(len(parts[0][0]), bool), np.zeros(len(parts[1][0]), bool)],
             lam=lam, dphi=dphi, spec=np.concatenate([p[1] for p in parts]).astype(np.float32), mapu=np.concatenate([p[2] for p in parts]).astype(np.float32))
    print("library", len(idx), flush=True)


def load():
    z = np.load(LIB)
    return {k: z[k] for k in z.files}


def _topk(Q, Lb, kmax, gain=False):
    """Nearest library entries (indices, (n, kmax)).  gain: distance after a least-squares gain per entry."""
    q = torch.as_tensor(np.asarray(Q, dtype=np.float32), device=DEV); lb = torch.as_tensor(np.asarray(Lb, dtype=np.float32), device=DEV)
    ll = (lb * lb).sum(1)
    out = []
    for a in range(0, len(q), 1024):
        qa = q[a:a + 1024]; ql = qa @ lb.T
        d = (qa * qa).sum(1, keepdim=True) - (ql ** 2 / ll[None] if gain else 2 * ql - ll[None])
        out.append(torch.topk(d, kmax, dim=1, largest=False).indices.cpu().numpy())
    return np.concatenate(out)


def estimate(lib, nb, k, what):
    j = nb[:, :k]
    if what == "seeds":
        lam = lib["lam"][j].mean(1)
        z = np.exp(1j * lib["dphi"][j]).mean(1)
        return dict(lam=lam, dphi=np.angle(z))
    if what == "spec":
        return lib["spec"][j].mean(1)
    mu = lib["mapu"][j].mean(1)
    M = np.ones((len(j), 82, 82), np.float32); M[:, IU[0], IU[1]] = mu; M[:, IU[1], IU[0]] = mu
    return M


def invert(lib, lab, task, k, sel=None):
    """task: 'T56' (map -> seeds), 'T4a' (map -> spectrum), 'T3a' (spectrum -> map)."""
    L_ = lib if sel is None else {kk: v[sel] for kk, v in lib.items()}
    if task in ("T56", "T4a"):
        nb = _topk(lab["map"][:, IU[0], IU[1]], L_["mapu"], max(KS))
    else:
        nb = _topk(lab["spec"], L_["spec"], max(KS), gain=True)
    return {kk: estimate(L_, nb, kk, dict(T56="seeds", T4a="spec", T3a="map")[task]) for kk in ([k] if k else KS)}


def choose():
    D = V.get_data(); lib = load()
    tr = V.labels(D, D.idx["train"], maps=True)
    sel = ~lib["is_train"]
    lam_t, dphi_t = V.seed_targets(D, tr["seeds"])
    res = {}
    for task in ("T56", "T4a", "T3a"):
        est = invert(lib, tr, task, None, sel)
        sc = {}
        for k, e in est.items():
            if task == "T56":
                s1 = V.summarize(V.pc_lam(e["lam"], lam_t)); s2 = V.summarize(V.pc_phi(e["dphi"], dphi_t))
                sc[k] = dict(lam_C0=s1["C0"], phi_C0=s2["C0"], score=s1["C0"] + s2["C0"])
            elif task == "T4a":
                s = V.summarize(V.pc_spec(D, e, tr["spec"])); sc[k] = dict(C0=s["C0"], score=s["C0"])
            else:
                s = V.summarize(V.pc_map(D, e, tr["map"])); sc[k] = dict(C0=s["C0"], score=s["C0"])
        kb = min(sc, key=lambda x: sc[x]["score"])
        res[task] = dict(k=int(kb), by_k={str(k): v for k, v in sc.items()})
        print(task, "k =", kb, {k: round(v["score"], 4) for k, v in sc.items()}, flush=True)
    V.jdump(res, os.path.join(V.CA13, "library_k.json"))


if __name__ == "__main__":
    {"build": build, "choose": choose}[sys.argv[1]]()
