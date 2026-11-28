"""v4 P2: physics base + learned correction delta.

    python src/v4_p2.py cache [train|val|test]   # 1,024-shot physics predictions of v2 ABC seed 0 (test only at FINAL)
    python src/v4_p2.py train --n 300 --mu 0.1 --seeds 0 1 2
Physics map factor L_phys = top-32 eigen-factor of the physics correlation map.  delta net input =
seed features (6) + PCA(32) of the physics map + physics spectrum (82), all standardised with
training statistics; output = dL (82x32) and dspec (82), last layer zero-initialised (training
starts from the physics prediction).  L = L_phys + dL, rho = normalize(L L^T), map = (rho+1)/2,
spectrum = physics spectrum + dspec.  Loss = RMSE(spec) + RMSE(map) + mu (mean dL^2 + mean dspec^2).
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C
from v4_common import V4, CK4, DEV
from data import Dataset
from v4_p1 import feats, trunk, llt_to_map, train_net, P

OUT = os.path.join(V4, "P2" + os.environ.get("MI_P2_SUFFIX", "")); os.makedirs(OUT, exist_ok=True)
K_FAC, N_PC = int(os.environ.get("MI_P2_K", "32")), 32       # MI_P2_K=82: full-rank factor (extra)


def cache_path(split):
    return os.path.join(OUT, f"physics_cache_{split}.npz")


def make_cache(split):
    if split == "test":
        os.environ["MI_TEST_UNLOCK"] = "1"
    ds = Dataset()
    name = ds.big_train(3000) if split == "train" else split
    s = ds.torch_split(name, DEV)
    m, _ = C.load_abc("ABC_s0", ds)
    t0 = time.time()
    sp, mp = C.mc_predict(m, s["seeds"], s["idx"], 1024, seed=2024, B=8)
    np.savez_compressed(cache_path(split), idx=s["idx"].cpu().numpy().astype(np.int64), spec=sp, map=mp)
    print(f"physics cache {split}: {sp.shape[0]} cases in {(time.time() - t0) / 60:.1f} min", flush=True)


def factor(map01, k=K_FAC):
    r = 2 * map01.double() - 1
    r = 0.5 * (r + r.transpose(1, 2))
    w, V = torch.linalg.eigh(r)
    return (V[:, :, -k:].flip(-1) * torch.sqrt(w[:, -k:].flip(-1).clamp_min(0))[:, None, :]).float()


class DeltaNet(nn.Module):
    def __init__(self, d_in, phys, widths=None):
        """phys: dict split -> (L (n,82,32), spec (n,82), x (n,d_in)) tensors."""
        super().__init__()
        self.body, d = trunk(d_in, widths) if widths else trunk(d_in)
        self.head = nn.Linear(d, P * K_FAC + P)
        with torch.no_grad():
            self.head.weight.zero_(); self.head.bias.zero_()
        self.phys = phys
        self.last = None

    def predict(self, x, L0, s0):
        y = self.head(self.body(x))
        dL = y[:, :P * K_FAC].view(-1, P, K_FAC); ds = y[:, P * K_FAC:]
        self.last = (dL, ds)
        return s0 + ds, llt_to_map(L0 + dL)

    def forward(self, x, b):
        if isinstance(b, str):
            L0, s0, _ = self.phys[b]
            return self.predict(x, L0, s0)
        L0, s0, _ = self.phys["train"]
        return self.predict(x, L0[b], s0[b])


def build_inputs(ds, splits, n):
    """Returns tr, va (data dicts), phys dict, X dict, standardisation stats."""
    tr_name = "train" if n == 300 else ds.big_train(3000)
    tr = ds.torch_split(tr_name, DEV)
    va = ds.torch_split("val", DEV)
    ct = np.load(cache_path("train"))
    pos = {int(i): j for j, i in enumerate(ct["idx"])}
    sel = [pos[int(i)] for i in tr["idx"].cpu().numpy().astype(np.int64)]
    caches = {"train": (ct["spec"][sel], ct["map"][sel])}
    for sname in splits:
        if sname != "train":
            c = np.load(cache_path(sname)); caches[sname] = (c["spec"], c["map"])
    mu = tr["seeds"][:, :2].mean(0); sd = tr["seeds"][:, :2].std(0)
    ptr = torch.tensor(caches["train"][1], device=DEV).reshape(len(sel), -1)
    pm = ptr.mean(0)
    U, S, V = torch.linalg.svd(ptr - pm, full_matrices=False)
    comps = V[:N_PC]                                                          # (N_PC, 6724)
    stats = {}

    def raw_x(seeds, sp, mp):
        pc = (torch.tensor(mp, device=DEV).reshape(len(mp), -1) - pm) @ comps.T
        return torch.cat([feats(seeds, mu, sd), pc, torch.tensor(sp, device=DEV)], 1)
    xtr = raw_x(tr["seeds"], *caches["train"])
    xm, xs = xtr.mean(0), xtr.std(0) + 1e-6
    phys, X = {}, {}
    for sname, (sp, mp) in caches.items():
        seeds = tr["seeds"] if sname == "train" else ds.torch_split(sname, DEV)["seeds"] if sname != "test" else None
        if sname == "test":
            os.environ["MI_TEST_UNLOCK"] = "1"
            seeds = ds.torch_split("test", DEV)["seeds"]
        x = (raw_x(seeds, sp, mp) - xm) / xs
        L0 = factor(torch.tensor(mp, device=DEV))
        phys[sname] = (L0, torch.tensor(sp, device=DEV), x)
        X[sname] = x
    return tr, va, phys, X


def main_train(a):
    ds = Dataset()
    ref = C.ref_rmse(ds, "val")
    tr, va, phys, X = build_inputs(ds, ["train", "val"], a.n)
    for s in a.seeds:
        name = f"delta_n{a.n}_mu{a.mu:g}_s{s}" + ("" if K_FAC == 32 else f"_k{K_FAC}") + a.tag
        out = os.path.join(OUT, name)
        if a.rename_old and os.path.exists(os.path.join(out, "final.json")):
            os.replace(out, out + a.rename_old)
            if os.path.exists(os.path.join(CK4, f"P2_{name}.pt")):
                os.replace(os.path.join(CK4, f"P2_{name}.pt"), os.path.join(CK4, f"P2_{name}{a.rename_old}.pt"))
            print("moved old", name, "->", name + a.rename_old)
        os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "final.json")):
            print(name, "done"); continue
        torch.manual_seed(s)
        widths = tuple(int(w) for w in a.widths.split(",")) if a.widths else None
        net = DeltaNet(X["train"].shape[1], phys, widths).to(DEV)
        steps, bs = (20000, 64) if a.n == 300 else (30000, 64)
        steps = a.steps or steps
        extra = lambda net_, b: a.mu * ((net_.last[0] ** 2).mean() + (net_.last[1] ** 2).mean())
        print(f"[{name}] train {X['train'].shape[0]} steps {steps}", flush=True)
        hist, mins = train_net(net, X["train"], tr, X["val"], va, steps, bs, lr=a.lr, wd=a.wd, seed=s, extra=extra, eval_every=50 if a.n == 300 else 500,
                               log=lambda x: print(x, flush=True))
        with torch.no_grad():
            ps, pm = net(X["val"], "val")
            dL, dsp = net.last
        ps, pm = ps.cpu().numpy(), pm.cpu().numpy()
        met = C.all_metrics(ps, pm, va["spec"], va["map"], ref)
        L0, s0, _ = phys["val"]
        base_map = llt_to_map(L0).cpu().numpy()
        np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=ps, val_map=pm, val_base_map=base_map,
                            val_base_spec=s0.cpu().numpy())
        torch.save(dict(state={k: v for k, v in net.state_dict().items()}, n=a.n, mu=a.mu, k=K_FAC, widths=widths), os.path.join(CK4, f"P2_{name}.pt"))
        fin = dict(name=name, n_train=int(X["train"].shape[0]), mu=a.mu, seed=s, steps=steps, minutes=mins, val=met, hist=hist,
                   dL_rms=float(dL.pow(2).mean().sqrt()), dspec_rms=float(dsp.pow(2).mean().sqrt()))
        C.jdump(fin, os.path.join(out, "final.json"))
        print(f"[{name}] VAL spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} | VRMSE map {met['map_vrmse']:.3f} skill map "
              f"{met['map_skill']:.3f} valid {met['map_valid_frac']:.2f} | dL rms {fin['dL_rms']:.3g} | {mins:.1f} min", flush=True)
        del net; torch.cuda.empty_cache()


def physics_only_metrics():
    """Metrics of the raw 1,024-shot physics cache and of its rank-32 factor (delta = 0) on val."""
    ds = Dataset(); va = ds.splits["val"]; ref = C.ref_rmse(ds, "val")
    c = np.load(cache_path("val"))
    r = dict(physics_1024=C.all_metrics(c["spec"], c["map"], va["spec"], va["map"], ref),
             physics_rank32=C.all_metrics(c["spec"], llt_to_map(factor(torch.tensor(c["map"]))).numpy(), va["spec"], va["map"], ref))
    C.jdump(r, os.path.join(OUT, "physics_base_val.json"))
    print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what"); ap.add_argument("split", nargs="?", default="train")
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--mu", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--rename-old", default="")
    ap.add_argument("--widths", default=""); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.what == "cache":
        if not os.path.exists(cache_path(a.split)):
            make_cache(a.split)
        if a.split == "val":
            physics_only_metrics()
    elif a.what == "train":
        main_train(a)
