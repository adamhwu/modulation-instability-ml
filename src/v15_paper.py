"""v15 same-budget baselines: the paper's own networks (SI Table S4 widths) with the clean seed encoding (ranked
wavelengths + (sin+1)/2, (cos+1)/2 of each ABSOLUTE phase; seed outputs add the pairwise differences), trained on one
budget rung (R6k / R12k / R28k) of one experiment.  Recipe = v13 rebuild / v14 (Adam 1e-3, batch 256, plateau halving
after 10 epochs, stop after 25 flat epochs, max 400; early stopping on a random 5% of the rung's cases, rng 1515 + exp).

    python src/v15_paper.py --exp 2 --task T3 --budget R6k --seeds 0 1 2      (GPU queue job)
Stores the checkpoint, the VAL1k prediction and the VAL1k C1 of each network.
"""
import os, sys, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v13_rebuild as RB
import v13_s5 as S5
import v14_common as W
import v15_common as U
from v5_common import DEV

PD = os.path.join(U.V15, "paper"); os.makedirs(PD, exist_ok=True)
SPEC = dict(T1=("seeds", "spec"), T2=("seeds", "map"), T3=("spec", "map"), T4=("map", "spec"), T56=("map", "seeds"))
WIDTH = {2: RB.WIDTH, 4: S5.WIDTH}
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


def encode(E, kind, lab, role):
    if kind == "seeds":
        y = W.seed_out(lab["seeds"], E.K, E.ns)
        ns = E.ns; y = y.copy(); y[:, ns:] = (y[:, ns:] + 1) / 2
        return y if role == "out" else y[:, :3 * ns]
    if kind == "spec":
        return lab["spec"] * E.f1()
    return lab["map"].reshape(len(lab["map"]), -1)


def decode(E, kind, y, mode="diff"):
    y = np.asarray(y, dtype=np.float64)
    if kind == "spec":
        return y / E.f1()
    if kind == "map":
        return y.reshape(len(y), 82, 82).astype(np.float32)
    z = y.copy(); z[:, E.ns:] = 2 * z[:, E.ns:] - 1
    return W.seed_decode(z, E.ns, mode)


def val_c1(E, kout, y, lab):
    """VAL C1 (%) of a raw network output: {'T': x} or for seeds {'T5': x, 'T6': best readout, 'readout': mode}."""
    if kout == "spec":
        return dict(C1=U.c1_spec(E, decode(E, "spec", y), lab["spec"]))
    if kout == "map":
        return dict(C1=U.c1_map(E, decode(E, "map", y), lab["map"]))
    r = {}
    for mode in ("diff", "abs"):
        lam, dphi = decode(E, "seeds", y, mode); l, p = U.c1_seeds(E, lam, dphi, lab["seeds"])
        r["T5"] = l; r["T6_" + mode] = p
    r["readout"] = "diff" if r["T6_diff"] <= r["T6_abs"] else "abs"; r["T6"] = r["T6_" + r["readout"]]
    return r


def name(exp, task, budget, s):
    return f"P{exp}_{task}_{budget}_s{s}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--task", required=True); ap.add_argument("--budget", default="R6k")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--max-epochs", type=int, default=400)
    a = ap.parse_args()
    if all(os.path.exists(os.path.join(PD, name(a.exp, a.task, a.budget, s) + ".json")) for s in a.seeds):
        print("all done"); return
    E = U.Exp(a.exp); kin, kout = SPEC[a.task]
    need_map = "map" in (kin, kout)
    tr = E.labels(a.budget, maps=need_map); n_all = len(tr["idx"])
    perm = np.random.default_rng(1515 + a.exp).permutation(n_all); n_es = int(round(0.05 * n_all))
    i_fit, i_es = np.sort(perm[n_es:]), np.sort(perm[:n_es])
    Xall = np.ascontiguousarray(encode(E, kin, tr, "in"), dtype=np.float32); Yall = np.ascontiguousarray(encode(E, kout, tr, "out"), dtype=np.float32)
    X = dict(fit=torch.as_tensor(Xall[i_fit], device=DEV), es=torch.as_tensor(Xall[i_es], device=DEV))
    Y = dict(fit=torch.as_tensor(Yall[i_fit], device=DEV), es=torch.as_tensor(Yall[i_es], device=DEV))
    del Xall, Yall
    va = E.labels("val", maps=need_map); Xva = encode(E, kin, va, "in").astype(np.float32)
    H = WIDTH[a.exp][a.task]
    for s in a.seeds:
        nm = name(a.exp, a.task, a.budget, s)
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
                v = float(sum(((m(X["es"][c:c + 1024]) - Y["es"][c:c + 1024]) ** 2).sum() for c in range(0, X["es"].shape[0], 1024)) / Y["es"].numel())
            sch.step(v)
            if v < best:
                best, best_ep = v, ep; best_state = {k: t.clone() for k, t in m.state_dict().items()}
            if ep - best_ep >= 25:
                break
        m.load_state_dict(best_state); m.eval()
        pv = RB.predict(m, Xva)
        met = val_c1(E, kout, pv, va)
        torch.save(dict(state=best_state, d_in=X["fit"].shape[1], d_out=Y["fit"].shape[1], H=H, exp=a.exp, task=a.task, budget=a.budget, seed=s), os.path.join(PD, nm + ".pt"))
        np.save(os.path.join(PD, nm + "_val.npy"), pv.astype(np.float32))
        U.jdump(dict(name=nm, exp=a.exp, task=a.task, budget=a.budget, seed=s, H=H, n_fit=int(n), best_epoch=best_ep, epochs=ep + 1, es_mse=best,
                     minutes=(time.time() - t1) / 60, val=met), os.path.join(PD, nm + ".json"))
        print(f"[{nm}] best epoch {best_ep} of {ep + 1}, es mse {best:.3e}, {(time.time() - t1) / 60:.1f} min | VAL1k {met}", flush=True)
        del m, opt; torch.cuda.empty_cache()
    # ensemble of the stored networks on VAL1k
    ys = [np.load(os.path.join(PD, name(a.exp, a.task, a.budget, s) + "_val.npy")) for s in a.seeds]
    met = val_c1(E, kout, np.mean(ys, 0), va)
    U.jdump(dict(exp=a.exp, task=a.task, budget=a.budget, n_nets=len(ys), val=met), os.path.join(PD, f"P{a.exp}_{a.task}_{a.budget}_ens.json"))
    print(f"[P{a.exp}_{a.task}_{a.budget} ens{len(ys)}] VAL1k {met}", flush=True)


def load(nm):
    ck = torch.load(os.path.join(PD, nm + ".pt"), map_location=DEV, weights_only=False)
    m = RB.net(ck["d_in"], ck["d_out"], ck["H"]).to(DEV); m.load_state_dict(ck["state"]); m.eval()
    return m, ck


if __name__ == "__main__":
    main()
