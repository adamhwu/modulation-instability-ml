"""v8: does the trace-jitter mechanism let a seeds-only model beat plain LL^T on the maps?

LL^T (k = 82, seed-exchange symmetric, trained on the 2,989 non-band cases, selected on the 70 non-band
val cases) with one structural addition: the covariance gets the rank-one terms a sideways jitter of
the single-shot spectrum produces,
    G = L L^T + t^2 u u^T + t2^2 (far u)(far u)^T,   u = (ds/dpixel) / (s + s0),   map = normalise(G),
still a valid correlation matrix by construction.  Modes:
    plain        no jitter term (control, same schedule)
    own          u from the network's OWN predicted spectrum (seeds-only; the map loss also shapes the spectrum)
    own_detach   as own, but the map loss does not reach the spectrum head
    meas         u from the MEASURED mean spectrum of the case (diagnostic mode, like the paper's spectrum -> map)
    *_t2         the same with the jitter strength t initialised at 2 instead of 0.5
    bridge       spectrum = cached PHYSICS spectrum (v6 pooled network P_s0) + learned residual; u from that spectrum
    bridge_plain as bridge, without the jitter term (control)
--drift adds the case index through an 8-knot spline (as the v5 drift reference).
Val only; no test or band labels are read.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v8_common as C8
from v8_common import V8, DEV
from v4_p1 import trunk, feats, mean_init, rmse, P
from physics import bspline_basis

N_KNOT, D_G = 8, 4


class LLTJ(nn.Module):
    def __init__(self, d_in, k, L0, s0, mode):
        super().__init__()
        self.body, d = trunk(d_in)
        self.spec = nn.Linear(d, P); self.L = nn.Linear(d, P * k); self.k, self.mode = k, mode
        with torch.no_grad():
            self.L.weight.zero_(); self.L.bias.copy_(L0.reshape(-1)); self.spec.weight.zero_(); self.spec.bias.copy_(s0)
            if mode.startswith("bridge"):
                self.spec.bias.zero_()
        self.lt = nn.Parameter(torch.tensor(math.log(2.0 if mode.endswith("_t2") else 0.5))); self.lt2 = nn.Parameter(torch.tensor(math.log(0.1))); self.ls0 = nn.Parameter(torch.tensor(math.log(0.03)))
        self.register_buffer("far", (P - 1 - torch.arange(P, dtype=torch.float32)) / (P - 1))

    def forward(self, x, smeas=None, sphys=None):
        h = self.body(x)
        s = sphys + self.spec(h) if self.mode.startswith("bridge") else nn.functional.softplus(self.spec(h))
        L = self.L(h).view(-1, P, self.k)
        G = L @ L.transpose(1, 2)
        if self.mode not in ("plain", "bridge_plain"):
            src = smeas if self.mode.startswith("meas") else (s.detach() if self.mode == "own_detach" else s)
            u = torch.gradient(src, dim=1)[0] / (src.clamp_min(0) + torch.exp(self.ls0))
            w = u * self.far[None]
            G = G + torch.exp(self.lt) ** 2 * u[:, :, None] * u[:, None, :] + torch.exp(self.lt2) ** 2 * w[:, :, None] * w[:, None, :]
        d = torch.sqrt(torch.diagonal(G, dim1=1, dim2=2) + 1e-6)
        return s, (G / (d[:, :, None] * d[:, None, :]) + 1) / 2


class Sym(nn.Module):
    def __init__(self, core, drift):
        super().__init__()
        self.core, self.drift = core, drift
        if drift:
            self.W = nn.Parameter(0.1 * torch.randn(N_KNOT, D_G))

    def forward(self, x, smeas=None, sphys=None):
        a, b = x[:, :6], x[:, 6:12]
        if self.drift:
            g = x[:, 12:] @ self.W
            a, b = torch.cat([a, g], 1), torch.cat([b, g], 1)
        s1, m1 = self.core(a, smeas, sphys); s2, m2 = self.core(b, smeas, sphys)
        return 0.5 * (s1 + s2), 0.5 * (m1 + m2)


def make_x(seeds, idx, mu, sd):
    f1 = feats(seeds, mu, sd); f2 = feats(seeds[:, [1, 0, 3, 2]], mu, sd)
    B = torch.as_tensor(bspline_basis(idx.cpu().numpy(), N_KNOT, 0.0, 60000.0), dtype=torch.float32, device=seeds.device)
    return torch.cat([f1, f2, B], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["plain", "own", "own_detach", "meas", "bridge_plain", "bridge"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--drift", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    D = C.V5Data()
    tr, va = D.torch("train"), D.torch("val_nb")
    mean = D.train_mean("train"); mu_map = np.asarray(mean["map"], dtype=np.float64)
    mu = tr["seeds"][:, :2].mean().repeat(2); sd = tr["seeds"][:, :2].std().repeat(2)
    Xtr, Xva = make_x(tr["seeds"], tr["idx"], mu, sd), make_x(va["seeds"], va["idx"], mu, sd)
    L0, s0 = mean_init(tr, 82)
    import v6_common as C6
    ptr, pva = C6.load_cache("P_s0", "train"), C6.load_cache("P_s0", "val_nb")
    assert np.array_equal(ptr["idx"], tr["idx"].cpu().numpy()) and np.array_equal(pva["idx"], va["idx"].cpu().numpy())
    Ptr = torch.as_tensor(ptr["spec"], dtype=torch.float32, device=DEV); Pva = torch.as_tensor(pva["spec"], dtype=torch.float32, device=DEV)
    path = os.path.join(V8, "llt_jitter.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    os.makedirs(os.path.join(V8, "llt_jit"), exist_ok=True)
    for drift in a.drift:
        for mode in a.modes:
            for s in a.seeds:
                name = f"{mode}{'_drift' if drift else ''}_s{s}"
                if name in res:
                    continue
                torch.manual_seed(s)
                net = Sym(LLTJ(6 + (D_G if drift else 0), 82, L0, s0, mode), bool(drift)).to(DEV)
                g = torch.Generator(device=DEV).manual_seed(s + 1)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
                best, best_state, best_step, t0 = 1e9, None, 0, time.time()
                for step in range(a.steps + 1):
                    if step % 250 == 0 or step == a.steps:
                        net.eval()
                        with torch.no_grad():
                            ps, pm = net(Xva, va["spec"], Pva)
                            v = rmse(ps, va["spec"]).item() + rmse(pm, va["map"]).item()
                        net.train()
                        if v < best:
                            best, best_step = v, step; best_state = {k: t.clone() for k, t in net.state_dict().items()}
                    if step == a.steps:
                        break
                    b = torch.randint(0, Xtr.shape[0], (64,), generator=g, device=DEV)
                    ps, pm = net(Xtr[b], tr["spec"][b], Ptr[b])
                    loss = rmse(ps, tr["spec"][b]) + rmse(pm, tr["map"][b])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
                net.load_state_dict(best_state); net.eval()
                with torch.no_grad():
                    ps, pm = net(Xva, va["spec"], Pva)
                met = C.summarize(C.per_case(ps, pm, va["spec"], va["map"], mean["spec"], mean["map"]))
                dc = C8.decomp(pm.cpu().numpy(), va["map"].cpu().numpy(), mu_map)
                c = net.core
                res[name] = dict(mode=mode, drift=int(drift), seed=s, best_step=best_step, val_spec=met["spec_rmse"], val_map=met["map_rmse"], map_skill=met["map_skill"], spec_skill=met["spec_skill"],
                                 valid=met["map_valid_frac"], pattern_corr=dc["corr"], size=dc["size"], t=float(torch.exp(c.lt)), t2=float(torch.exp(c.lt2)), s0=float(torch.exp(c.ls0)), minutes=(time.time() - t0) / 60)
                C.jdump(res, path)
                if s == 0:
                    torch.save(dict(state=net.state_dict(), mu=mu.cpu(), sd=sd.cpu(), mode=mode, drift=int(drift)), os.path.join(V8, "llt_jit", f"{name}.pt"))
                    np.savez_compressed(os.path.join(V8, "llt_jit", f"{name}_val.npz"), spec=ps.cpu().numpy(), map=pm.cpu().numpy().astype(np.float32))
                r = res[name]
                print(f"[{name:22s}] VAL spec {r['val_spec']:.4f} map {r['val_map']:.4f} skill {r['map_skill']:+.3f} pattern corr {r['pattern_corr']:+.3f} valid {r['valid']:.2f} | best step {best_step} | t {r['t']:.2f} t2 {r['t2']:.2f} s0 {r['s0']:.3f} | {r['minutes']:.1f} min", flush=True)
                del net
    print("\nmode (3-seed mean)            val spec   val map   map skill   pattern corr")
    for drift in a.drift:
        for mode in a.modes:
            L = [v for v in res.values() if v["mode"] == mode and v["drift"] == drift]
            if L:
                print(f"{mode + ('_drift' if drift else ''):28s} {np.mean([v['val_spec'] for v in L]):.4f}     {np.mean([v['val_map'] for v in L]):.4f}    {np.mean([v['map_skill'] for v in L]):+.3f}       {np.mean([v['pattern_corr'] for v in L]):+.3f}   (n={len(L)})", flush=True)


if __name__ == "__main__":
    main()
