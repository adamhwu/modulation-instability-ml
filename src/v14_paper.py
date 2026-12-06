"""v14 clean baselines: the paper's own networks (SI Table S4 widths) on the SAME real data as our models (2,989 cases),
with the clean seed encoding (ranked wavelengths min-max + (sin+1)/2, (cos+1)/2 of each ABSOLUTE phase; seed outputs
add (sin+1)/2, (cos+1)/2 of each pairwise difference).  Recipe = v13 rebuild (Adam 1e-3, batch 256, plateau halving
after 10, stop after 25 flat epochs, max 400; early stopping on a random 5% of the training cases).

    python src/v14_paper.py --exp 4 --task T2 --seeds 0       (GPU queue job)
exp 2: T1, T2, T56 (T3 and T4 have no seed input or output: the v13 data-matched rebuild T3_3k / T4_3k is already clean).
"""
import os, sys, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v13_rebuild as RB
import v13_s5 as S5
import v14_common as W
from v14_tasks import Exp, SPEC
from v5_common import DEV

PD = os.path.join(W.V14, "paper"); os.makedirs(PD, exist_ok=True)
WIDTH = {2: RB.WIDTH, 4: S5.WIDTH}
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


def encode(E, kind, lab, role):
    if kind == "seeds":
        y = W.seed_out(lab["seeds"], E.K, E.ns)
        ns = E.ns; y = y.copy(); y[:, ns:] = (y[:, ns:] + 1) / 2
        return y if role == "out" else y[:, :3 * ns]
    if kind == "spec":
        return lab["spec"] * V.factors(E.D)["f1"]
    return lab["map"].reshape(len(lab["map"]), -1)


def decode(E, kind, y, mode="diff"):
    y = np.asarray(y, dtype=np.float64)
    if kind == "spec":
        return y / V.factors(E.D)["f1"]
    if kind == "map":
        return y.reshape(len(y), 82, 82).astype(np.float32)
    z = y.copy(); z[:, E.ns:] = 2 * z[:, E.ns:] - 1
    return W.seed_decode(z, E.ns, mode)


def name(exp, task, s):
    return f"P{exp}_{task}_s{s}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--max-epochs", type=int, default=400)
    a = ap.parse_args()
    E = Exp(a.exp); kin, kout = SPEC[a.task]
    perm = np.random.default_rng(1315 if a.exp == 2 else 1415).permutation(len(E.idx["train"])); n_es = int(round(0.05 * len(perm)))
    tr = E.labels("train")
    pick = lambda L, ii: {k: (v[ii] if hasattr(v, "__len__") and len(v) == len(perm) else v) for k, v in L.items()}
    L_fit, L_es = pick(tr, np.sort(perm[n_es:])), pick(tr, np.sort(perm[:n_es]))
    T = lambda L, k, r: torch.as_tensor(np.ascontiguousarray(encode(E, k, L, r), dtype=np.float32), device=DEV)
    X = dict(fit=T(L_fit, kin, "in"), es=T(L_es, kin, "in")); Y = dict(fit=T(L_fit, kout, "out"), es=T(L_es, kout, "out"))
    va = E.labels("val"); Xva = encode(E, kin, va, "in").astype(np.float32)
    H = WIDTH[a.exp][a.task]
    for s in a.seeds:
        nm = name(a.exp, a.task, s)
        if os.path.exists(os.path.join(PD, nm + ".json")):
            print(nm, "done"); continue
        torch.manual_seed(s); t1 = time.time()
        m = RB.net(X["fit"].shape[1], Y["fit"].shape[1], H).to(DEV)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
        g = torch.Generator(device=DEV).manual_seed(100 + s)
        best, best_ep, best_state, n = 1e9, 0, None, X["fit"].shape[0]
        for ep in range(a.max_epochs):
            m.train(); pp = torch.randperm(n, generator=g, device=DEV)
            for b in range(0, n, 256):
                j = pp[b:b + 256]
                loss = ((m(X["fit"][j]) - Y["fit"][j]) ** 2).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                v = float(((m(X["es"]) - Y["es"]) ** 2).mean())
            sch.step(v)
            if v < best:
                best, best_ep = v, ep; best_state = {k: t.clone() for k, t in m.state_dict().items()}
            if ep - best_ep >= 25:
                break
        m.load_state_dict(best_state); m.eval()
        pv = RB.predict(m, Xva)
        torch.save(dict(state=best_state, d_in=X["fit"].shape[1], d_out=Y["fit"].shape[1], H=H, exp=a.exp, task=a.task, seed=s), os.path.join(PD, nm + ".pt"))
        np.save(os.path.join(PD, nm + "_val.npy"), pv.astype(np.float32))
        W.jdump(dict(name=nm, exp=a.exp, task=a.task, seed=s, H=H, n_fit=int(n), best_epoch=best_ep, epochs=ep + 1, es_mse=best, minutes=(time.time() - t1) / 60),
                os.path.join(PD, nm + ".json"))
        print(f"[{nm}] best epoch {best_ep} of {ep + 1}, es mse {best:.3e}, {(time.time() - t1) / 60:.1f} min", flush=True)
        del m, opt; torch.cuda.empty_cache()


def load(nm):
    ck = torch.load(os.path.join(PD, nm + ".pt"), map_location=DEV, weights_only=False)
    m = RB.net(ck["d_in"], ck["d_out"], ck["H"]).to(DEV); m.load_state_dict(ck["state"]); m.eval()
    return m, ck


if __name__ == "__main__":
    main()
