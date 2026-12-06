"""v13 rebuild track: the paper-style 5-layer MLP (input, 3 hidden, output) for each task, in the paper's data units.

    python src/v13_rebuild.py --task T1 --track rb --seeds 0 1 2      (GPU queue job)
Tasks (paper encoding, Methods): seeds4 = (l1n, l2n, (sin dphi + 1)/2, (cos dphi + 1)/2) of the wavelength-ranked
seeds, wavelengths min-max over the sampled range; spectra scaled so the dataset's largest peak = 1; maps
(rho+1)/2 as a 6,724-vector (diagonal included).
  T1 seeds4 -> spectrum   T2 seeds4 -> map   T3 spectrum -> map   T4 map -> spectrum   T56 map -> seeds4
Tracks: rb = the ~40,200 non-band pool cases outside P3k (early stopping on a fixed random 5% of them);
        3k = the 2,989 training cases (agent addition, data-matched; early stopping on a random 5%, rng 1315).
Network: the paper's own widths (SI Table S4, experimental 2-seed IDs 7-11), ReLU hidden layers, linear output, MSE.
Adam 1e-3 with TF32 matmuls (the paper used Matlab SGDM, lr 0.015-0.017, 300-700 epochs), batch 256, learning rate
halved after 10 epochs without improvement, stop after 25, max 400.
Saves checkpoints + val_nb predictions only; held-out predictions are made by the final scoring script.
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
from v5_common import DEV

RB = os.path.join(V.V13, "rebuild")
os.makedirs(RB, exist_ok=True)
SPEC = dict(T1=("seeds", "spec"), T2=("seeds", "map"), T3=("spec", "map"), T4=("map", "spec"), T56=("map", "seeds"),
            T1P=("seedsP", "spec"), T2P=("seedsP", "map"))          # agent addition: absolute phases as well (6 inputs)
WIDTH = dict(T1P=(4096, 512, 256), T2P=(1024, 4096, 16384), T1=(4096, 512, 256), T2=(1024, 4096, 16384), T3=(1024, 4096, 16384), T4=(4096, 512, 256), T56=(16384, 4096, 1024))   # SI Table S4
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


def seeds4(D, seeds):
    lam, dphi = V.seed_targets(D, seeds)
    return np.concatenate([lam, ((np.sin(dphi) + 1) / 2)[:, None], ((np.cos(dphi) + 1) / 2)[:, None]], 1)


def encode(D, kind, lab):
    f1 = V.factors(D)["f1"]
    if kind == "seeds":
        return seeds4(D, lab["seeds"])
    if kind == "seedsP":                                   # ranked wavelengths + sin/cos of BOTH absolute phases
        c = V.canon(lab["seeds"]); lam = (c[:, :2] - D.K["lam_min"]) / (D.K["lam_max"] - D.K["lam_min"])
        return np.concatenate([lam, (np.sin(c[:, 2:]) + 1) / 2, (np.cos(c[:, 2:]) + 1) / 2], 1)
    if kind == "spec":
        return lab["spec"] * f1
    return lab["map"].reshape(len(lab["map"]), -1)


def decode(D, kind, y):
    """Network output -> prediction in our scoring units: spec (ours), map (n,82,82), seeds (lam (n,2), dphi)."""
    y = np.asarray(y, dtype=np.float64)
    if kind == "spec":
        return y / V.factors(D)["f1"]
    if kind == "map":
        return y.reshape(len(y), 82, 82).astype(np.float32)
    return dict(lam=y[:, :2], dphi=np.arctan2(2 * y[:, 2] - 1, 2 * y[:, 3] - 1))


def net(d_in, d_out, H):
    h1, h2, h3 = H
    return nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, h3), nn.ReLU(), nn.Linear(h3, d_out))


def name(task, track, seed):
    return f"{task}_{track}_s{seed}"


def load_model(task, track, seed):
    ck = torch.load(os.path.join(RB, name(task, track, seed) + ".pt"), map_location=DEV, weights_only=False)
    m = net(ck["d_in"], ck["d_out"], ck["H"]).to(DEV); m.load_state_dict(ck["state"]); m.eval()
    return m


@torch.no_grad()
def predict(m, X, bs=2048):
    out = []
    for a in range(0, len(X), bs):
        out.append(m(torch.as_tensor(np.asarray(X[a:a + bs]), dtype=torch.float32, device=DEV)).cpu().numpy())
    return np.concatenate(out)


def score(D, task, pred_raw, lab):
    """val-style scoring of a decoded prediction against labels (all conventions)."""
    kin, kout = SPEC[task]
    p = decode(D, kout, pred_raw)
    if kout == "spec":
        return dict(spec=V.summarize(V.pc_spec(D, p, lab["spec"])))
    if kout == "map":
        return dict(map=V.summarize(V.pc_map(D, p, lab["map"])))
    lam, dphi = V.seed_targets(D, lab["seeds"])
    return dict(lam=V.summarize(V.pc_lam(p["lam"], lam, D.K["lam_max"] - D.K["lam_min"])), phi=V.summarize(V.pc_phi(p["dphi"], dphi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(SPEC)); ap.add_argument("--track", default="rb", choices=("rb", "3k"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--max-epochs", type=int, default=400)
    a = ap.parse_args()
    D = V.get_data()
    kin, kout = SPEC[a.task]
    need_map = "map" in (kin, kout)
    if a.track == "rb":
        fit, es = D.idx["rb_fit"], D.idx["rb_es"]
    else:
        perm = np.random.default_rng(1315).permutation(D.idx["train"]); n_es = int(round(0.05 * len(perm)))
        fit, es = np.sort(perm[n_es:]), np.sort(perm[:n_es])
    t0 = time.time()
    L_fit, L_es, L_va = (V.labels(D, i, maps=need_map) for i in (fit, es, D.idx["val_nb"]))
    X = {k: torch.as_tensor(np.ascontiguousarray(encode(D, kin, L), dtype=np.float32), device=DEV) for k, L in (("fit", L_fit), ("es", L_es))}
    Y = {k: torch.as_tensor(np.ascontiguousarray(encode(D, kout, L), dtype=np.float32), device=DEV) for k, L in (("fit", L_fit), ("es", L_es))}
    Xva = encode(D, kin, L_va).astype(np.float32)
    del L_fit, L_es
    print(f"[{a.task}/{a.track}] data loaded: fit {len(fit)}, es {len(es)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    H = WIDTH[a.task]
    for s in a.seeds:
        nm = name(a.task, a.track, s)
        if os.path.exists(os.path.join(RB, nm + ".json")):
            print(nm, "done"); continue
        torch.manual_seed(s); t1 = time.time()
        m = net(X["fit"].shape[1], Y["fit"].shape[1], H).to(DEV)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
        g = torch.Generator(device=DEV).manual_seed(100 + s)
        best, best_ep, best_state, n = 1e9, 0, None, X["fit"].shape[0]
        for ep in range(a.max_epochs):
            m.train()
            perm = torch.randperm(n, generator=g, device=DEV)
            for b in range(0, n, 256):
                j = perm[b:b + 256]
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
        pv = predict(m, Xva)
        met = score(D, a.task, pv, L_va)
        torch.save(dict(state=best_state, d_in=X["fit"].shape[1], d_out=Y["fit"].shape[1], H=H, task=a.task, track=a.track, seed=s), os.path.join(RB, nm + ".pt"))
        np.save(os.path.join(RB, nm + "_val.npy"), pv.astype(np.float32))
        V.jdump(dict(name=nm, task=a.task, track=a.track, seed=s, H=H, n_fit=int(len(fit)), n_es=int(len(es)), best_epoch=best_ep, epochs=ep + 1,
                     es_mse=best, minutes=(time.time() - t1) / 60, val_nb=met), os.path.join(RB, nm + ".json"))
        print(f"[{nm}] best epoch {best_ep} of {ep + 1}, es mse {best:.3e}, {(time.time() - t1) / 60:.1f} min | val {met}", flush=True)
        del m, opt; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
