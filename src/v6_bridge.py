"""v6 bridge networks: an LL^T map network joined to a trained physics network.

    python src/v6_bridge.py --physics b2 --variant sum_both --seeds 0 1 2
The physics run for bridge seed s is <physics>_s<s> (cached statistics, v6_cache.py), so the three
bridge seeds sit on three independently trained physics networks.

Every variant is a seed-exchange-symmetric network (the physics is exchange symmetric, so its
features are the same for both seed orders) with
  spectrum = physics spectrum + residual(x)          (residual head zero-initialised)
  map      = normalise(G),  G = L L^T                          ('llt')
                            G = diag(a) R_phys diag(a) + L L^T  ('sum'; a > 0 per pixel, learned)
R_phys = 2 m_phys - 1 is the physics Pearson map (positive semi-definite), so every map is a valid
correlation matrix by construction.  If a -> 0 the map is a pure LL^T map; if L -> 0 it is the physics
map with a learned per-pixel weighting.
Inputs x:  'seeds' = the v5 reference's seed features;  'phys' = physics features only (log mean
spectrum and the physics map's off-diagonal row means, standardised);  'both' = concatenation.
Variants: llt_seeds (LL^T map, physics spectrum + residual), llt_both, llt_phys, sum_seeds, sum_both,
sum_phys.  Training exactly as the v5 reference (AdamW 1e-3, batch 64, cosine over 30,000 steps,
val every 250 steps on the 70 non-band val cases, best state kept) plus early stopping 6,000 steps
after the best state.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v6_common as C6
from v6_common import V6, CK6, DEV
from v4_p1 import trunk, feats, mean_init, rmse, P
from physics import bspline_basis

torch.backends.cuda.matmul.allow_tf32 = False
OFF = C.offdiag_mask()


def phys_feats(spec, mp):
    """(n,82) spectrum, (n,82,82) map in [0,1] -> (n,164) raw physics features."""
    r = 2 * mp - 1
    msk = torch.as_tensor(OFF, device=mp.device)
    row = (r * msk).sum(-1) / msk.sum(-1)
    return torch.cat([torch.log(spec.clamp_min(1e-4)), row], 1)


class Head(nn.Module):
    def __init__(self, d_in, L0, s_dummy=None, k=82, mode="llt"):
        super().__init__()
        self.body, d = trunk(d_in)
        self.L = nn.Linear(d, P * k); self.k = k
        self.res = nn.Linear(d, P)
        self.mode = mode
        with torch.no_grad():
            self.L.weight.zero_(); self.L.bias.copy_(L0.reshape(-1))
            self.res.weight.zero_(); self.res.bias.zero_()
        if mode == "sum":
            self.a = nn.Linear(d, P)
            with torch.no_grad():
                self.a.weight.zero_(); self.a.bias.fill_(float(np.log(np.expm1(0.5))))   # softplus -> a = 0.5
        if mode == "sumR":                                                                # one weight per pixel per route
            self.a = nn.Linear(d, 3 * P)
            with torch.no_grad():
                self.a.weight.zero_(); self.a.bias.fill_(float(np.log(np.expm1(0.5 / np.sqrt(3)))))

    def forward(self, x, rphys):
        h = self.body(x)
        L = self.L(h).view(-1, P, self.k)
        G = L @ L.transpose(1, 2)
        a = None
        if self.mode == "sum":
            a = F.softplus(self.a(h))
            G = G + a[:, :, None] * rphys * a[:, None, :]
        elif self.mode == "sumR":                                                         # rphys (B, 3, P, P): each route's own map
            a = F.softplus(self.a(h)).view(-1, 3, P)
            G = G + (a[:, :, :, None] * rphys * a[:, :, None, :]).sum(1)
        d = torch.sqrt(torch.diagonal(G, dim1=1, dim2=2) + 1e-6)
        return self.res(h), (G / (d[:, :, None] * d[:, None, :]) + 1) / 2, a


class Bridge(nn.Module):
    """Symmetric wrapper: x = [x(order 1), x(order 2)], physics stats shared by both orders."""

    def __init__(self, d_in, L0, mode):
        super().__init__()
        self.head, self.d = Head(d_in, L0, mode=mode), d_in

    def forward(self, x, sphys, mphys):
        rphys = 2 * mphys - 1
        r1, m1, a1 = self.head(x[:, :self.d], rphys); r2, m2, a2 = self.head(x[:, self.d:], rphys)
        out = dict(spec=sphys + 0.5 * (r1 + r2), map=0.5 * (m1 + m2))
        if a1 is not None:
            out["a"] = 0.5 * (a1 + a2)
        return out


class Inputs:
    """Feature builder with standardisation fitted on the training set."""

    def __init__(self, kind, tr_seeds, tr_pf, n_pc=8):
        self.kind = kind
        self.mu = tr_seeds[:, :2].mean().repeat(2); self.sd = tr_seeds[:, :2].std().repeat(2)
        self.pm, self.ps = tr_pf.mean(0), tr_pf.std(0) + 1e-6
        self.pv, self.pz_sd = None, None
        if kind.endswith("8"):                                   # physics features compressed to 8 principal components
            z = (tr_pf - self.pm) / self.ps
            _, _, Vh = torch.linalg.svd(z, full_matrices=False)
            self.pv = Vh[:n_pc].T.contiguous()
            self.pz_sd = (z @ self.pv).std(0) + 1e-6

    def __call__(self, seeds, pf):
        z = (pf - self.pm) / self.ps
        if getattr(self, "pv", None) is not None:
            z = (z @ self.pv) / self.pz_sd
        out = []
        k = self.kind.rstrip("8")
        for sd in (seeds, seeds[:, [1, 0, 3, 2]]):
            f = feats(sd, self.mu, self.sd)
            out.append({"seeds": f, "phys": z, "both": torch.cat([f, z], 1)}[k])
        return torch.cat(out, 1)

    @property
    def d(self):
        return D_IN[self.kind]


D_IN = {"seeds": 6, "phys": 164, "both": 170, "phys8": 8, "both8": 14}


def load_set(D, phys_run, split, labels=True, routes=False):
    c = C6.load_cache(phys_run + ("_routes" if routes else ""), split)
    assert np.array_equal(c["idx"], D.idx[split])
    a = D.torch(split) if labels else D.torch_inputs(split)
    a["sphys"] = torch.tensor(c["spec"], device=DEV); a["mphys"] = torch.tensor(c["map"], device=DEV)
    a["pf"] = phys_feats(a["sphys"], a["mphys"])
    if routes:
        z = np.load(C6.cache_path(phys_run + "_routes", split))
        a["mphysR"] = torch.tensor(np.stack([z[f"map_R{r}"] for r in (1, 2, 3)], 1), device=DEV)
    return a


def build(variant, tr):
    mode, kind = variant.split("_")
    L0, _ = mean_init(tr, 82)
    inp = Inputs(kind, tr["seeds"], tr["pf"])
    return Bridge(inp.d, L0, mode).to(DEV), inp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--physics", required=True, help="physics run family, e.g. b2 (uses b2_s<seed>)")
    ap.add_argument("--variant", required=True, choices=["llt_seeds", "llt_both", "llt_phys", "sum_seeds", "sum_both", "sum_phys", "llt_both8", "sum_both8", "llt_phys8", "sum_phys8", "sumR_seeds", "sumR_both8"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=250); ap.add_argument("--patience", type=int, default=6000)
    ap.add_argument("--tag", default="", help="suffix for the run name (code tests)")
    a = ap.parse_args()
    D = C.V5Data()
    mean = D.train_mean("train")
    for s in a.seeds:
        prun = f"{a.physics}_s{s}"
        name = f"{a.variant}__{prun}{a.tag}"
        out = os.path.join(V6, "bridge", name); os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "final.json")):
            print(name, "done"); continue
        R_ = a.variant.startswith("sumR")
        tr, va = load_set(D, prun, "train", routes=R_), load_set(D, prun, "val_nb", routes=R_)
        mk = "mphysR" if R_ else "mphys"
        torch.manual_seed(s)
        net, inp = build(a.variant, tr)
        Xtr, Xva = inp(tr["seeds"], tr["pf"]), inp(va["seeds"], va["pf"])
        g = torch.Generator(device=DEV).manual_seed(s + 1)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        best, best_state, best_step, hist, t0 = 1e9, None, 0, [], time.time()
        for step in range(a.steps + 1):
            if step % a.eval_every == 0 or step == a.steps:
                net.eval()
                with torch.no_grad():
                    o = net(Xva, va["sphys"], va[mk])
                    vs, vm = rmse(o["spec"], va["spec"]).item(), rmse(o["map"], va["map"]).item()
                net.train()
                hist.append(dict(step=step, val_spec=vs, val_map=vm))
                if vs + vm < best:
                    best, best_step = vs + vm, step; best_state = {k: v.clone() for k, v in net.state_dict().items()}
                if step - best_step >= a.patience:
                    break
            if step == a.steps:
                break
            b = torch.randint(0, Xtr.shape[0], (a.bs,), generator=g, device=DEV)
            o = net(Xtr[b], tr["sphys"][b], tr[mk][b])
            loss = rmse(o["spec"], tr["spec"][b]) + rmse(o["map"], tr["map"][b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        net.load_state_dict(best_state); net.eval()
        with torch.no_grad():
            o = net(Xva, va["sphys"], va[mk])
        pc = C.per_case(o["spec"], o["map"], va["spec"], va["map"], mean["spec"], mean["map"])
        met = C.summarize(pc)
        phys_only = C.summarize(C.per_case(va["sphys"], va["mphys"], va["spec"], va["map"], mean["spec"], mean["map"]))
        extra = {}
        if "a" in o:
            extra["a_mean_val"] = float(o["a"].mean()); extra["a_pixel_mean_val"] = o["a"].mean(0).cpu().numpy().tolist()
            if R_:
                extra["a_route_mean_val"] = o["a"].mean((0, 2)).cpu().numpy().tolist()
        torch.save(dict(state=net.state_dict(), variant=a.variant, physics=prun, mu=inp.mu.cpu(), sd=inp.sd.cpu(), pm=inp.pm.cpu(), ps=inp.ps.cpu(),
                        pv=None if inp.pv is None else inp.pv.cpu(), pz_sd=None if inp.pz_sd is None else inp.pz_sd.cpu()),
                   os.path.join(CK6, f"bridge_{name}.pt"))
        C.jdump(dict(name=name, variant=a.variant, physics=prun, seed=s, best_step=best_step, stopped_at=step, minutes=(time.time() - t0) / 60,
                     val_nb=met, val_nb_physics_alone=phys_only, hist=hist, **extra), os.path.join(out, "final.json"))
        print(f"[{name}] VAL(non-band) spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} skill {met['map_skill']:+.3f} valid {met['map_valid_frac']:.2f} "
              f"| physics alone {phys_only['spec_rmse']:.4f} / {phys_only['map_rmse']:.4f} | best step {best_step}, stopped {step} | "
              f"{(time.time() - t0) / 60:.1f} min" + (f" | a mean {extra['a_mean_val']:.3f}" if extra else ""), flush=True)
        del net; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
