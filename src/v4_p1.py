"""v4 P1: valid-by-construction map network (LL^T) and the paper-style MLP at 300 / 2,989 / full.

    python src/v4_p1.py --kind llt --n 300 --seeds 0 1 2
    python src/v4_p1.py --kind paper --n full --seeds 0 1 2
kind 'llt'  : one MLP trunk 6->256->512->1024->2048, heads spectrum (82, softplus) and L (82x32);
              rho = D^-1/2 L L^T D^-1/2 (D = diag L L^T), map = (rho+1)/2 -> always a valid
              correlation matrix.  Loss RMSE(spec) + RMSE(map); best state by val spec+map.
kind 'paper': the v2 baseline (two 5-layer MLPs, sigmoid map head symmetrised), each net's best
              state by its own val RMSE (as in v2).
n: 300 (standard), 2989 (v2 big_train set), full (all 59,700 cases not in val/test).
Step-based budgets, AdamW + cosine.  Val only; checkpoints saved for the single final test score.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C
from v4_common import V4, CK4, DEV
from data import Dataset

torch.backends.cuda.matmul.allow_tf32 = False
P = 82
WIDTHS = (256, 512, 1024, 2048)


def feats(seeds, mu, sd):
    lam = (seeds[:, :2] - mu) / sd
    ph = seeds[:, 2:4]
    return torch.cat([lam, torch.cos(ph), torch.sin(ph)], 1)


def trunk(d_in, widths=WIDTHS):
    layers, d = [], d_in
    for w in widths:
        layers += [nn.Linear(d, w), nn.ReLU()]
        d = w
    return nn.Sequential(*layers), d


def llt_to_map(L, eps=1e-6):
    G = L @ L.transpose(1, 2)
    d = torch.sqrt(torch.diagonal(G, dim1=1, dim2=2) + eps)
    rho = G / (d[:, :, None] * d[:, None, :])
    return (rho + 1) / 2


def mean_init(tr, k=32):
    """Rank-k factor of the train-mean correlation map, and inverse-softplus of the mean spectrum."""
    r = (2 * tr["map"].mean(0) - 1).double()
    w, V = torch.linalg.eigh(r)
    L0 = (V[:, -k:].flip(-1) * torch.sqrt(w[-k:].flip(-1).clamp_min(0))[None]).float()
    s = tr["spec"].mean(0).clamp_min(1e-4)
    s0 = s + torch.log(-torch.expm1(-s))                                     # softplus^-1
    return L0, s0


class LLT(nn.Module):
    """init='mean' (default from 19:25): last-layer weights zero, biases = train-mean spectrum and
    the rank-k factor of the train-mean map, so training starts from the mean predictor."""


    def __init__(self, d_in=6, k=32, L0=None, s0=None):
        super().__init__()
        self.body, d = trunk(d_in)
        self.spec = nn.Linear(d, P)
        self.L = nn.Linear(d, P * k)
        self.k = k
        if L0 is not None:
            with torch.no_grad():
                self.L.weight.zero_(); self.L.bias.copy_(L0.reshape(-1))
                self.spec.weight.zero_(); self.spec.bias.copy_(s0)

    def forward(self, x):
        h = self.body(x)
        return nn.functional.softplus(self.spec(h)), llt_to_map(self.L(h).view(-1, P, self.k))


class SymNet(nn.Module):
    """Exact seed-exchange invariance: f_sym(x) = (f(x) + f(swap x)) / 2.  Input = [feat(seeds), feat(swapped)].
    The average of two valid correlation maps is valid."""

    def __init__(self, net, d):
        super().__init__()
        self.net, self.d = net, d

    def forward(self, x):
        s1, m1 = self.net(x[:, :self.d]); s2, m2 = self.net(x[:, self.d:])
        return 0.5 * (s1 + s2), 0.5 * (m1 + m2)


def make_x(seeds, idx, mu, sd, sym=False, use_idx=False):
    """features; sym -> [f(seeds), f(seeds with the two seeds exchanged)]; use_idx -> + case index / 60000."""
    def one(sdz):
        f = feats(sdz, mu, sd)
        return torch.cat([f, (idx[:, None] / 60000.0)], 1) if use_idx else f
    x = one(seeds)
    if sym:
        x = torch.cat([x, one(seeds[:, [1, 0, 3, 2]])], 1)
    return x


class Paper(nn.Module):
    def __init__(self, d_in=6):
        super().__init__()
        b1, d = trunk(d_in); self.snet = nn.Sequential(b1, nn.Linear(d, P))
        b2, d = trunk(d_in); self.mnet = nn.Sequential(b2, nn.Linear(d, P * P))

    def forward(self, x):
        s = nn.functional.softplus(self.snet(x))
        m = torch.sigmoid(self.mnet(x).view(-1, P, P))
        return s, 0.5 * (m + m.transpose(1, 2))


def rmse(a, b):
    return torch.sqrt(((a - b) ** 2).mean())


def load_train(ds, n):
    """-> dict(seeds, spec, map) torch tensors on DEV (maps in [0,1])."""
    if n == "full":
        pool = C.full_pool(ds)
        mp = torch.from_numpy(np.asarray(pool["r"])).to(DEV)
        mp = (mp + 1) / 2
        return dict(seeds=torch.tensor(pool["seeds"], dtype=torch.float32, device=DEV),
                    spec=torch.tensor(pool["spec"], dtype=torch.float32, device=DEV), map=mp,
                    idx=torch.tensor(pool["idx"], dtype=torch.float32, device=DEV))
    name = "train" if int(n) == 300 else ds.big_train(3000)
    return ds.torch_split(name, DEV)


def train_net(net, Xtr, tr, Xva, va, steps, bs, lr=1e-3, wd=1e-5, seed=0, eval_every=500, sep_heads=False,
              extra=None, log=print):
    """Generic step-based trainer.  extra(net, batch_idx, out) -> additional loss term (P2 uses it)."""
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = Xtr.shape[0]
    best = dict(tot=1e9, spec=1e9, map=1e9)
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    best_spec_state, best_map_state = best_state, best_state
    hist = []
    t0 = time.time()
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                ps, pm = net(Xva) if extra is None else net(Xva, "val")
                vs, vm = rmse(ps, va["spec"]).item(), rmse(pm, va["map"]).item()
            net.train()
            hist.append(dict(step=step, val_spec=vs, val_map=vm, t=time.time() - t0))
            if vs + vm < best["tot"]:
                best["tot"] = vs + vm; best_state = {k: v.clone() for k, v in net.state_dict().items()}
            if vs < best["spec"]:
                best["spec"] = vs; best_spec_state = {k: v.clone() for k, v in net.state_dict().items()}
            if vm < best["map"]:
                best["map"] = vm; best_map_state = {k: v.clone() for k, v in net.state_dict().items()}
            if step % (eval_every * 10) == 0 or step == steps:
                log(f"  step {step} val spec {vs:.4f} map {vm:.4f} ({(time.time() - t0) / 60:.1f} min)")
        if step == steps:
            break
        b = torch.randint(0, n, (bs,), generator=g, device=DEV)
        ps, pm = net(Xtr[b]) if extra is None else net(Xtr[b], b)
        loss = rmse(ps, tr["spec"][b]) + rmse(pm, tr["map"][b])
        if extra is not None:
            loss = loss + extra(net, b)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if sep_heads:
        # paper-style: spec net from its best-spec state, map net from its best-map state
        sd = {k: (best_spec_state[k] if k.startswith("snet") else best_map_state[k]) for k in best_state}
        net.load_state_dict(sd)
    else:
        net.load_state_dict(best_state)
    net.eval()
    return hist, (time.time() - t0) / 60


BUDGET = {("llt", "300"): (20000, 64), ("llt", "2989"): (30000, 64), ("llt", "full"): (30000, 256),
          ("paper", "300"): (20000, 64), ("paper", "2989"): (30000, 64), ("paper", "full"): (30000, 256)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True); ap.add_argument("--n", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--tag", default="")
    ap.add_argument("--init", default="mean", choices=["mean", "random"])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=0, help="default 50 steps at n=300, else 500")
    ap.add_argument("--sym", action="store_true", help="exact seed-exchange invariance (group average)")
    ap.add_argument("--use-idx", action="store_true", help="case index (acquisition order) as an extra input")
    a = ap.parse_args()
    ds = Dataset()
    tr = load_train(ds, a.n)
    va = ds.torch_split("val", DEV)
    ref = C.ref_rmse(ds, "val")
    mu = tr["seeds"][:, :2].mean(0); sd = tr["seeds"][:, :2].std(0)
    if a.sym:                                    # pooled statistics so both seed orders share one scale
        mu = tr["seeds"][:, :2].mean().repeat(2); sd = tr["seeds"][:, :2].std().repeat(2)
    Xtr = make_x(tr["seeds"], tr["idx"], mu, sd, a.sym, a.use_idx)
    Xva = make_x(va["seeds"], va["idx"], mu, sd, a.sym, a.use_idx)
    d_in = 6 + int(a.use_idx)
    steps, bs = BUDGET[(a.kind, a.n)]
    steps = a.steps or steps
    for s in a.seeds:
        name = f"{a.kind}_n{a.n}_s{s}{a.tag}"
        out = os.path.join(V4, "P1", name); os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "final.json")):
            print(name, "done"); continue
        torch.manual_seed(s)
        if a.kind == "llt":
            L0, s0 = mean_init(tr, a.k) if a.init == "mean" else (None, None)
            net = LLT(d_in=d_in, k=a.k, L0=L0, s0=s0).to(DEV)
        else:
            net = Paper(d_in=d_in).to(DEV)
        if a.sym:
            net = SymNet(net, d_in).to(DEV)
        print(f"[{name}] train cases {Xtr.shape[0]} steps {steps} bs {bs}", flush=True)
        ev_every = a.eval_every or (50 if a.n == "300" else 500)
        hist, mins = train_net(net, Xtr, tr, Xva, va, steps, bs, seed=s, sep_heads=(a.kind == "paper"), eval_every=ev_every,
                               log=lambda x: print(x, flush=True))
        with torch.no_grad():
            ps, pm = net(Xva)
        ps, pm = ps.cpu().numpy(), pm.cpu().numpy()
        met = C.all_metrics(ps, pm, va["spec"], va["map"], ref)
        np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=ps, val_map=pm)
        torch.save(dict(state=net.state_dict(), mu=mu.cpu(), sd=sd.cpu(), kind=a.kind, k=a.k, sym=a.sym, use_idx=a.use_idx, d_in=d_in),
                   os.path.join(CK4, f"P1_{name}.pt"))
        fin = dict(name=name, kind=a.kind, init=a.init if a.kind == "llt" else "default", k=a.k, sym=a.sym, use_idx=a.use_idx, n_train=int(Xtr.shape[0]), seed=s, steps=steps, bs=bs, minutes=mins, val=met,
                   hist=hist, paper_ref=dict(map_rmse=0.081, spec_rmse=0.041, note="paper: 2-seed expt, ~57k train, 3,000 val cases"))
        C.jdump(fin, os.path.join(out, "final.json"))
        print(f"[{name}] VAL spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} | map VRMSE {met['map_vrmse']:.3f} "
              f"skill {met['map_skill']:.3f} valid {met['map_valid_frac']:.2f} | {mins:.1f} min", flush=True)
        del net; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
