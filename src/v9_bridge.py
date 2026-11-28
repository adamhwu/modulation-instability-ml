"""v9 goal 1: LL^T map heads on a trained physics network (v6 bridge recipe, several heads per network).

    python src/v9_bridge.py --run W_s0 --variant sum_seeds --seeds 0 1 2 [--drift] [--wd 1e-5]
spectrum = physics spectrum + residual(x); map = normalise(diag(a) R_phys diag(a) + L L^T) ('sum') or
normalise(L L^T) ('llt').  Same training as the v6 bridge (AdamW 1e-3, batch 64, cosine over 30,000
steps, val every 250 steps on the 70 non-band val cases, best state kept, stop 6,000 steps after it).
New here: all head seeds sit on ONE physics run (so they can be averaged into an ensemble, which is
still a valid map), and --drift adds the case index through an 8-knot spline (as the v5 drift LL^T).
Physics statistics come from the cache (v9_common.cache_run / v6_cache).  Val only.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v6_common as C6
import v6_bridge as B6
import v9_common as C9
from v9_common import V9, DEV
from v4_p1 import mean_init, rmse
from physics import bspline_basis

N_KNOT, D_G = 8, 4
BD = os.path.join(V9, "bridge")


class BridgeD(nn.Module):
    """v6 Bridge with an optional drift input g(n) = B(n) W shared by both seed orders."""

    def __init__(self, d_in, L0, mode, drift):
        super().__init__()
        self.d, self.drift = d_in, drift
        self.head = B6.Head(d_in + (D_G if drift else 0), L0, mode=mode)
        if drift:
            self.W = nn.Parameter(0.1 * torch.randn(N_KNOT, D_G))

    def forward(self, x, sphys, mphys):
        rphys = 2 * mphys - 1
        a, b = x[:, :self.d], x[:, self.d:2 * self.d]
        if self.drift:
            g = x[:, 2 * self.d:] @ self.W
            a, b = torch.cat([a, g], 1), torch.cat([b, g], 1)
        r1, m1, _ = self.head(a, rphys); r2, m2, _ = self.head(b, rphys)
        return dict(spec=sphys + 0.5 * (r1 + r2), map=0.5 * (m1 + m2))


def load_set(D, run, split, labels=True):
    c = C9.load_cache(run, split)
    assert np.array_equal(c["idx"], D.idx[split])
    a = D.torch(split) if labels else D.torch_inputs(split)
    a["sphys"] = torch.tensor(c["spec"], device=DEV); a["mphys"] = torch.tensor(c["map"], device=DEV)
    a["pf"] = B6.phys_feats(a["sphys"], a["mphys"])
    return a


def make_x(inp, s, drift):
    x = inp(s["seeds"], s["pf"])
    if drift:
        x = torch.cat([x, torch.as_tensor(bspline_basis(s["idx"].cpu().numpy(), N_KNOT, 0.0, 60000.0), dtype=torch.float32, device=DEV)], 1)
    return x


def run_name(a_run, variant, drift, tag, seed):
    return f"{variant}{'_dr' if drift else ''}{tag}__{a_run}__h{seed}"


def predict(name, D, split, labels=False):
    """Predictions of a stored head on a split (numpy spec, map)."""
    ck = torch.load(os.path.join(BD, f"{name}.pt"), map_location=DEV, weights_only=False)
    s = load_set(D, ck["run"], split, labels=labels)
    mode, kind = ck["variant"].split("_")
    inp = B6.Inputs.__new__(B6.Inputs)
    inp.kind, inp.mu, inp.sd, inp.pm, inp.ps, inp.pv, inp.pz_sd = kind, ck["mu"].to(DEV), ck["sd"].to(DEV), ck["pm"].to(DEV), ck["ps"].to(DEV), None, None
    net = BridgeD(B6.D_IN[kind], torch.zeros(82, 82, device=DEV), mode, ck["drift"]).to(DEV)
    net.load_state_dict(ck["state"]); net.eval()
    out_s, out_m = [], []
    with torch.no_grad():
        X = make_x(inp, s, ck["drift"])
        for i in range(0, X.shape[0], 256):
            o = net(X[i:i + 256], s["sphys"][i:i + 256], s["mphys"][i:i + 256])
            out_s.append(o["spec"].cpu().numpy()); out_m.append(o["map"].cpu().numpy())
    return np.concatenate(out_s), np.concatenate(out_m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--variant", default="sum_seeds")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--drift", action="store_true")
    ap.add_argument("--wd", type=float, default=1e-5); ap.add_argument("--tag", default="")
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--patience", type=int, default=6000)
    ap.add_argument("--train-set", default="train")
    a = ap.parse_args()
    D = C9.add_train6k(C.V5Data()); mean = D.train_mean("train")
    tr, va = load_set(D, a.run, a.train_set), load_set(D, a.run, "val_nb")
    van = {k: va[k].cpu().numpy() for k in ("spec", "map")}
    mode, kind = a.variant.split("_")
    L0, _ = mean_init(tr, 82)
    for s in a.seeds:
        name = run_name(a.run, a.variant, a.drift, a.tag, s)
        if os.path.exists(os.path.join(BD, f"{name}.json")):
            print(name, "done"); continue
        torch.manual_seed(s)
        inp = B6.Inputs(kind, tr["seeds"], tr["pf"])
        net = BridgeD(inp.d, L0, mode, a.drift).to(DEV)
        Xtr, Xva = make_x(inp, tr, a.drift), make_x(inp, va, a.drift)
        g = torch.Generator(device=DEV).manual_seed(s + 1)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        best, best_state, best_step, t0 = 1e9, None, 0, time.time()
        for step in range(a.steps + 1):
            if step % 250 == 0 or step == a.steps:
                net.eval()
                with torch.no_grad():
                    o = net(Xva, va["sphys"], va["mphys"])
                    v = rmse(o["spec"], va["spec"]).item() + rmse(o["map"], va["map"]).item()
                net.train()
                if v < best:
                    best, best_step = v, step; best_state = {k: t.clone() for k, t in net.state_dict().items()}
                if step - best_step >= a.patience:
                    break
            if step == a.steps:
                break
            b = torch.randint(0, Xtr.shape[0], (64,), generator=g, device=DEV)
            o = net(Xtr[b], tr["sphys"][b], tr["mphys"][b])
            loss = rmse(o["spec"], tr["spec"][b]) + rmse(o["map"], tr["map"][b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        net.load_state_dict(best_state); net.eval()
        with torch.no_grad():
            o = net(Xva, va["sphys"], va["mphys"])
        ps, pm = o["spec"].cpu().numpy(), o["map"].cpu().numpy()
        met, _ = C9.metrics(ps, pm, van, mean)
        torch.save(dict(state=net.state_dict(), variant=a.variant, run=a.run, drift=a.drift, mu=inp.mu.cpu(), sd=inp.sd.cpu(), pm=inp.pm.cpu(), ps=inp.ps.cpu()), os.path.join(BD, f"{name}.pt"))
        np.savez_compressed(os.path.join(BD, f"{name}_val.npz"), spec=ps, map=pm.astype(np.float32))
        C.jdump(dict(name=name, run=a.run, variant=a.variant, drift=a.drift, wd=a.wd, seed=s, best_step=best_step, minutes=(time.time() - t0) / 60, val_nb=met), os.path.join(BD, f"{name}.json"))
        print(f"[{name}] VAL spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} skill {met['map_skill']:+.3f} | aligned {met['al_spec_rmse']:.4f} / {met['al_map_rmse']:.4f} | pattern {met['pattern_corr']:.3f} "
              f"| best step {best_step} | {(time.time() - t0) / 60:.1f} min", flush=True)
        del net; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
