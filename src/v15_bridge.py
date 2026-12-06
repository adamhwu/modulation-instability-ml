"""v15 bridge for tasks 1-2 (seeds -> spectrum and map), both experiments, one budget rung, clean track.

    python src/v15_bridge.py --exp 2 --budget R6k --tag BR --runs W_s0 L1_s0 --heads 0 1 2 3 4 5 6 7     (GPU queue job)
    python src/v15_bridge.py --exp 4 --budget R6k --tag B4 --runs P4a --heads 0 ... 7
    python src/v15_bridge.py --exp 2 --budget R6k --tag BRcv --runs W_s0 L1_s0 --heads 0 1 --fold 0 --nfold 4   (cross-fit)
Model = the v9 / v14 bridge: spectrum = physics spectrum + residual head; map = normalise(diag(a) R_phys diag(a) + L L^T)
(valid by construction); the head sees only the seeds: standardised wavelengths + cos, sin of each ABSOLUTE phase,
averaged over every ordering of the seeds (2 orderings for 2 seeds, 24 for 4), so it is a symmetric function of the
seeds.  --runs none = no physics (spectrum = train mean + head, map = L L^T).
Recipe (v14): AdamW 1e-3, wd 1e-5, batch 64, cosine over 30,000 steps, evaluation every 250 steps on VAL1k, best kept,
stop 6,000 steps after the best.  --loss c1 trains on mean per-case RMSE (the metric).
--fold f: trains without fold f of the rung (fixed permutation, rng 1520) and stores the out-of-fold predictions.
"""
import os, sys, time, argparse, itertools, math
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_bridge as B6
import v13_common as V
import v15_common as U
from v5_common import DEV

BD = os.path.join(U.V15, "bridge"); os.makedirs(BD, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True


def phys_arrays(exp, run, split):
    if run == "none":
        return None
    if exp == 2:
        import v15_phys as P
        return P.load(run, split)
    import v15_phys4 as P4
    return P4.load(run, split)


def load_set(E, run, split, labels=True, n=None):
    c = phys_arrays(E.exp, run, split)
    s = {}
    if labels:
        lab = E.labels(split)
        s["spec"] = torch.as_tensor(np.asarray(lab["spec"], dtype=np.float32), device=DEV); s["map"] = torch.as_tensor(lab["map"], device=DEV)
        seeds = lab["seeds"]
    else:
        seeds = c["seeds"] if c is not None else np.asarray(E.D.ds.raw["seeds"][E.idx[split]] if E.exp == 2 else E.D.seeds[E.idx[split]])
    if c is not None:
        assert np.array_equal(c["idx"], E.idx[split]), (run, split)
        s["sphys"] = torch.as_tensor(c["spec"].astype(np.float32), device=DEV); s["mphys"] = torch.as_tensor(c["map"], device=DEV)   # map stays float16
    s["seeds"] = torch.as_tensor(np.asarray(seeds, dtype=np.float32), device=DEV)
    return s


class BridgeN(nn.Module):
    def __init__(self, ns, L0, phys, mu, sd, smean, widths=None):
        super().__init__()
        self.ns, self.phys = ns, phys
        self.head = B6.Head(3 * ns, L0, mode="sum" if phys else "llt")
        if widths:
            from v4_p1 import trunk
            self.head.body, d = trunk(3 * ns, tuple(widths))
            for nm_ in ("L", "res", "a"):
                if hasattr(self.head, nm_):
                    old = getattr(self.head, nm_); new = nn.Linear(d, old.out_features)
                    with torch.no_grad():
                        new.weight.zero_(); new.bias.copy_(old.bias)
                    setattr(self.head, nm_, new)
        self.register_buffer("mu", torch.as_tensor(mu)); self.register_buffer("sd", torch.as_tensor(sd)); self.register_buffer("smean", smean.clone())
        self.register_buffer("perms", torch.as_tensor(list(itertools.permutations(range(ns)))))

    def forward(self, seeds, sphys=None, mphys=None):
        ns = self.ns; B = seeds.shape[0]; P = self.perms.shape[0]
        lam = (seeds[:, :ns] - self.mu) / self.sd; ph = seeds[:, ns:]
        lam = lam[:, self.perms]; ph = ph[:, self.perms]                                   # (B, P, ns)
        x = torch.cat([lam, torch.cos(ph), torch.sin(ph)], 2).reshape(B * P, 3 * ns)
        rphys = None
        if self.phys:
            rphys = (2 * mphys.float() - 1)[:, None].expand(-1, P, -1, -1).reshape(B * P, 82, 82)
        r, m, _ = self.head(x, rphys)
        base = sphys if self.phys else self.smean[None]
        return dict(spec=base + r.view(B, P, 82).mean(1), map=m.view(B, P, 82, 82).mean(1))


def L0_of(map_mean):
    r = (2 * map_mean - 1).double(); w, Vv = torch.linalg.eigh(r)
    return (Vv[:, -82:].flip(-1) * torch.sqrt(w[-82:].flip(-1).clamp_min(0))[None]).float()


def rmse(a, b):
    return torch.sqrt(((a - b) ** 2).mean())


def c1loss(a, b):
    return torch.sqrt(((a - b) ** 2).flatten(1).mean(1) + 1e-10).mean()


@torch.no_grad()
def run_net(net, s, bs=250):
    S_, M_ = [], []
    for i in range(0, s["seeds"].shape[0], bs):
        o = net(s["seeds"][i:i + bs], s["sphys"][i:i + bs] if "sphys" in s else None, s["mphys"][i:i + bs] if "mphys" in s else None)
        S_.append(o["spec"]); M_.append(o["map"])
    return torch.cat(S_), torch.cat(M_)


def c1_pair(E, ps, pm, s):
    cs = 100 * float(torch.sqrt(((ps - s["spec"]) ** 2).mean(1)).mean()) * E.f1()
    cm = 100 * float(torch.sqrt(((pm - s["map"]) ** 2).flatten(1).mean(1)).mean())
    return cs, cm


def name(a, run, h):
    f = "" if a["fold"] is None else f"_f{a['fold']}"
    return f"{a['tag']}{a['exp']}_{a['budget']}{f}__{run}__h{h}"


def build(E, a, tr_spec_mean, tr_map_mean, mu, sd, phys):
    return BridgeN(E.ns, L0_of(tr_map_mean), phys, mu, sd, tr_spec_mean, a.get("widths")).to(DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--budget", default="R6k"); ap.add_argument("--tag", default="BR")
    ap.add_argument("--runs", nargs="+", default=["W_s0", "L1_s0"]); ap.add_argument("--heads", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--patience", type=int, default=6000); ap.add_argument("--loss", default="rmse")
    ap.add_argument("--fold", type=int, default=None); ap.add_argument("--nfold", type=int, default=4); ap.add_argument("--widths", type=int, nargs="+", default=None)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-5)
    a = vars(ap.parse_args())
    E = U.Exp(a["exp"]); paper = U.PAPER[a["exp"]]
    lf = c1loss if a["loss"] == "c1" else rmse
    for run in a["runs"]:
        todo = [h for h in a["heads"] if not os.path.exists(os.path.join(BD, name(a, run, h) + ".json"))]
        if not todo:
            continue
        tr, va = load_set(E, run, a["budget"]), load_set(E, run, "val")
        n_all = tr["seeds"].shape[0]
        if a["fold"] is not None:
            fold = torch.as_tensor(np.random.default_rng(1520).permutation(n_all) % a["nfold"], device=DEV)
            i_tr = torch.nonzero(fold != a["fold"]).squeeze(1); i_oof = torch.nonzero(fold == a["fold"]).squeeze(1)
        else:
            i_tr = torch.arange(n_all, device=DEV)
        mu = float(tr["seeds"][i_tr][:, :E.ns].mean()); sd = float(tr["seeds"][i_tr][:, :E.ns].std())
        smean = tr["spec"][i_tr].mean(0); mmean = tr["map"][i_tr].mean(0)
        phys = run != "none"
        for h in todo:
            nm = name(a, run, h)
            torch.manual_seed(h); t0 = time.time()
            net = build(E, a, smean, mmean, mu, sd, phys)
            g = torch.Generator(device=DEV).manual_seed(h + 1)
            opt = torch.optim.AdamW(net.parameters(), lr=a["lr"], weight_decay=a["wd"])
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a["steps"])
            best, best_state, best_step, best_c = 1e9, None, 0, None
            for step in range(a["steps"] + 1):
                if step % 250 == 0:
                    net.eval()
                    ps, pm = run_net(net, va); cs, cm = c1_pair(E, ps, pm, va)
                    v = cs / paper["T1"] + cm / paper["T2"]
                    net.train()
                    if v < best:
                        best, best_step, best_c = v, step, (cs, cm); best_state = {k: t.clone() for k, t in net.state_dict().items()}
                    if (step - best_step >= a["patience"] and step >= 2000) or step == a["steps"]:
                        break
                b = i_tr[torch.randint(0, i_tr.shape[0], (a["bs"],), generator=g, device=DEV)]
                o = net(tr["seeds"][b], tr["sphys"][b] if phys else None, tr["mphys"][b] if phys else None)
                loss = lf(o["spec"], tr["spec"][b]) + lf(o["map"], tr["map"][b])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            net.load_state_dict(best_state); net.eval()
            ps, pm = run_net(net, va)
            np.savez(os.path.join(BD, nm + "_val.npz"), spec=ps.cpu().numpy(), map=pm.cpu().numpy().astype(np.float16))
            if a["fold"] is not None:
                so = {k: v[i_oof] for k, v in tr.items()}
                po, pmo = run_net(net, so)
                np.savez(os.path.join(BD, nm + "_oof.npz"), spec=po.cpu().numpy(), map=pmo.cpu().numpy().astype(np.float16), pos=i_oof.cpu().numpy())
            torch.save(dict(state=best_state, a=a, run=run, mu=mu, sd=sd, smean=smean.cpu(), mmean=mmean.cpu(), phys=phys), os.path.join(BD, nm + ".pt"))
            U.jdump(dict(name=nm, run=run, h=h, n_train=int(i_tr.shape[0]), best_step=best_step, val=dict(T1=best_c[0], T2=best_c[1]), minutes=(time.time() - t0) / 60), os.path.join(BD, nm + ".json"))
            print(f"[{nm}] VAL1k spec {best_c[0]:.3f} map {best_c[1]:.3f} at step {best_step} | {(time.time() - t0) / 60:.1f} min", flush=True)
            del net, opt; torch.cuda.empty_cache()
        del tr, va; torch.cuda.empty_cache()
    if a["fold"] is None:
        ens_val(E, a)


def members(a):
    return [(run, h) for run in a["runs"] for h in a["heads"] if os.path.exists(os.path.join(BD, name(a, run, h) + "_val.npz"))]


def ens_val(E, a):
    mem = members(a); S, M = 0.0, 0.0
    for run, h in mem:
        z = np.load(os.path.join(BD, name(a, run, h) + "_val.npz")); S = S + z["spec"]; M = M + z["map"].astype(np.float32); z.close()
    S /= len(mem); M /= len(mem)
    lab = E.labels("val")
    r = dict(n=len(mem), T1=U.c1_spec(E, S, lab["spec"]), T2=U.c1_map(E, M, lab["map"]))
    U.jdump(dict(a=a, val=r), os.path.join(BD, f"{a['tag']}{a['exp']}_{a['budget']}_ens.json"))
    print(f"[{a['tag']}{a['exp']}_{a['budget']} ens{len(mem)}] VAL1k {r}", flush=True)
    return S, M


@torch.no_grad()
def predict(E, tag, budget, runs, heads, split=None, s_by_run=None):
    """Average of the stored heads -> numpy spec (n,82), map (n,82,82).  split: a cached split (inputs only), or
    s_by_run: {run: dict(seeds, sphys, mphys) tensors} for arbitrary seeds."""
    a = dict(tag=tag, exp=E.exp, budget=budget, fold=None)
    S, M, k = 0.0, 0.0, 0
    for run in runs:
        s = s_by_run[run] if s_by_run is not None else load_set(E, run, split, labels=False)
        for h in heads:
            p = os.path.join(BD, name(a, run, h) + ".pt")
            if not os.path.exists(p):
                continue
            ck = torch.load(p, map_location=DEV, weights_only=False)
            net = build(E, ck["a"], ck["smean"].to(DEV), ck["mmean"].to(DEV), ck["mu"], ck["sd"], ck["phys"]); net.load_state_dict(ck["state"]); net.eval()
            ps, pm = run_net(net, s); S = S + ps; M = M + pm; k += 1
            del net
        del s; torch.cuda.empty_cache()
    return (S / k).cpu().numpy(), (M / k).cpu().numpy()


if __name__ == "__main__":
    main()
