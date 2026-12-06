"""v14 task heads (bridge recipe), clean track.

    python src/v14_tasks.py --exp 2 --task T3 --mode syn --heads 0 1 2 3      (GPU queue job)
exp 2: T3 spectrum -> map, T4 map -> spectrum, T56 map -> seeds (T1/T2 are the clean bridge, v14_bridge.py).
exp 4: T1 seeds -> spectrum, T2 seeds -> map, T3, T4, T56 (no 4-seed physics exists, so real data only).
Modes: real = the 2,989 real training cases only; syn (exp 2 only) = every step one batch of 64 real cases + one batch
of 64 SYNTHETIC cases.  A synthetic case = clean bridge prediction at random seeds (v14_syn.py) + the residual
(measured - clean bridge) of a random real training case, spectrum and map residual from the SAME case (keeps the
acquisition-state coupling between them), inflated by the val/train residual ratio; map clipped to [0, 1].  Residuals
are redrawn at every step, so the synthetic set never repeats.
Models (v13 heads): map out = LL^T head (k = 82, train-mean init); spectrum / seeds out = MLP 256-512-1024-2048 with
the output bias at the train mean.  Inputs: spectrum standardised per pixel; map = top-64 PCs of the training maps'
strict upper triangle (standardised); seeds = ranked wavelengths + sin, cos of each ABSOLUTE phase.
Seed outputs: ranked wavelengths + sin, cos of each absolute phase + sin, cos of each pairwise difference; the phase
difference is read either directly ('diff') or from the absolute outputs ('abs'), chosen on val.
Training: AdamW 1e-3, wd 1e-5, cosine over 30,000 steps, val RMSE every 250 steps (70 val cases), best kept,
stop after `patience` steps without improvement (6,000 real, 10,000 syn).
"""
import os, sys, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v13_heads as HD
import v14_common as W
from v4_p1 import mean_init
from v5_common import DEV

TD = os.path.join(W.V14, "tasks"); os.makedirs(TD, exist_ok=True)
SPEC = dict(T1=("seeds", "spec"), T2=("seeds", "map"), T3=("spec", "map"), T4=("map", "spec"), T56=("map", "seeds"))
IU = HD.IU
SYN = os.path.join(W.CA14, "syn_bank.npz")


class Exp:
    """Data access for one experiment: labels, K constants, seed encodings."""

    def __init__(self, exp):
        self.exp = exp; self.ns = exp
        if exp == 2:
            self.D = V.get_data(); self.K = self.D.K
            self.idx = dict(train=self.D.idx["train"], val=self.D.idx["val_nb"], P3k=self.D.idx["P3k"], band=self.D.idx["band"])
        else:
            import v13_s5 as S5
            self.D = S5.D4(); self.K = self.D.K
            s = W.sets4(); self.idx = dict(train=s["train4"], val=s["val4"], P3k4=self.D.idx["P3k4"])

    def labels(self, split):
        if self.exp == 2:
            return V.labels(self.D, self.idx[split])
        return self.D.labels(self.idx[split])

    def enc_seeds(self, seeds):
        return W.enc2(self.D, seeds) if self.exp == 2 else W.enc4(self.K, seeds)

    def seed_out(self, seeds):
        return W.seed_out(seeds, self.K, self.ns)


def full_map(u):
    """(B, 3321) strict upper triangle -> (B, 82, 82) symmetric with unit diagonal."""
    M = torch.zeros(u.shape[0], 82, 82, device=u.device, dtype=u.dtype)
    M[:, IU[0], IU[1]] = u
    M = M + M.transpose(1, 2)
    M[:, torch.arange(82), torch.arange(82)] = 1.0
    return M


class GFeats:
    """v13 Feats on the GPU (for synthetic batches)."""

    def __init__(self, fe):
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
        self.smu, self.ssd, self.mmu, self.mV, self.msd = t(fe.smu), t(fe.ssd), t(fe.mmu), t(fe.mV), t(fe.msd)

    def spec(self, s):
        return (s - self.smu) / self.ssd

    def map(self, u):
        return ((u - self.mmu) @ self.mV) / self.msd


def inputs(E, fe, kin, lab):
    if kin == "seeds":
        return torch.tensor(E.enc_seeds(lab["seeds"]), dtype=torch.float32, device=DEV)
    return torch.tensor(getattr(fe, kin)(lab[kin]), dtype=torch.float32, device=DEV)


def targets(E, kout, lab):
    if kout == "seeds":
        return torch.tensor(E.seed_out(lab["seeds"]), dtype=torch.float32, device=DEV)
    return torch.tensor(np.asarray(lab[kout]), dtype=torch.float32, device=DEV)


def build(E, kout, d_in, tr_lab, widths=None, jit=False):
    if kout == "map":
        L0, _ = mean_init({"map": torch.tensor(tr_lab["map"].mean(0, keepdims=True), device=DEV),
                           "spec": torch.tensor(np.asarray(tr_lab["spec"]), dtype=torch.float32, device=DEV)}, 82)
        return HD.MapNet(d_in, L0, "sum" if jit else "llt").to(DEV)
    b0 = tr_lab["spec"].mean(0) if kout == "spec" else E.seed_out(tr_lab["seeds"]).mean(0)
    net = HD.VecNet(d_in, len(b0), torch.tensor(b0, dtype=torch.float32))
    if widths:                                                        # wider trunk (agent variant)
        from v4_p1 import trunk
        net.body, d = trunk(d_in, tuple(widths)); net.out = torch.nn.Linear(d, len(b0))
        with torch.no_grad():
            net.out.weight.zero_(); net.out.bias.copy_(torch.tensor(b0, dtype=torch.float32))
    return net.to(DEV)


def fwd(net, kout, x, J=None):
    return net([x]) if J is None else net([x], (J + 1) / 2)


def jit_map(spec, floor=0.02):
    """v8 trace-jitter term from the MEASURED spectrum: R = u u^T / max(u^2), u = (ds/dpx) / s (s floored)."""
    s = np.asarray(spec, dtype=np.float64); u = np.gradient(s, axis=1) / np.maximum(s, floor)
    R = u[:, :, None] * u[:, None, :] / (u ** 2).max(1)[:, None, None]
    return torch.tensor(R, dtype=torch.float32, device=DEV)


def name(exp, task, mode, h):
    return f"E{exp}_{task}_{mode}_h{h}"


def load_syn():
    z = np.load(SYN)
    g = lambda k, dt=torch.float32: torch.tensor(z[k], dtype=dt, device=DEV)
    S = dict(seeds=z["seeds"], bspec=g("bspec"), bmap=g("bmap", torch.float16), rspec=g("rspec"), rmap=g("rmap", torch.float16),
             infl_s=float(z["infl_s"]), infl_m=float(z["infl_m"]))
    z.close()
    return S


def syn_batch(S, gf, kin, kout, yseed, b, g):
    i = torch.randint(0, S["bspec"].shape[0], (b,), generator=g, device=DEV)
    j = torch.randint(0, S["rspec"].shape[0], (b,), generator=g, device=DEV)
    spec = S["bspec"][i] + S["infl_s"] * S["rspec"][j]
    u = (S["bmap"][i].float() + S["infl_m"] * S["rmap"][j].float()).clamp(0, 1)
    x = gf.spec(spec) if kin == "spec" else gf.map(u)
    y = full_map(u) if kout == "map" else (spec if kout == "spec" else yseed[i])
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--task", required=True, choices=list(SPEC))
    ap.add_argument("--mode", default="real", choices=("real", "syn")); ap.add_argument("--heads", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--wsyn", type=float, default=1.0); ap.add_argument("--tag", default=""); ap.add_argument("--jit", action="store_true"); ap.add_argument("--widths", type=int, nargs="+", default=None)
    a = ap.parse_args()
    patience = a.patience or (10000 if a.mode == "syn" else 6000)
    E = Exp(a.exp); kin, kout = SPEC[a.task]
    tr, va = E.labels("train"), E.labels("val")
    fe = HD.Feats(tr)
    xtr, xva = inputs(E, fe, kin, tr), inputs(E, fe, kin, va)
    ytr, yva = targets(E, kout, tr), targets(E, kout, va)
    stub = dict(map=tr["map"].mean(0, keepdims=True), spec=tr["spec"], seeds=tr["seeds"])
    Jtr, Jva = (jit_map(tr["spec"]), jit_map(va["spec"])) if a.jit else (None, None)
    assert not (a.jit and (a.mode == 'syn' or kin != 'spec'))
    if a.mode == "syn":
        assert a.exp == 2
        S = load_syn(); gf = GFeats(fe)
        yseed = torch.tensor(E.seed_out(S["seeds"]), dtype=torch.float32, device=DEV)
        print(f"syn bank: {S['bspec'].shape[0]} synthetic seeds, {S['rspec'].shape[0]} residuals, inflation spec {S['infl_s']:.3f} map {S['infl_m']:.3f}", flush=True)
    for h in a.heads:
        nm = name(a.exp, a.task, a.mode + a.tag, h)
        if os.path.exists(os.path.join(TD, nm + ".json")):
            print(nm, "done"); continue
        torch.manual_seed(h); t0 = time.time()
        net = build(E, kout, xtr.shape[1], stub, a.widths, a.jit)
        g = torch.Generator(device=DEV).manual_seed(h + 1)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        best, best_state, best_step = 1e9, None, 0
        for step in range(a.steps + 1):
            if step % 250 == 0:
                net.eval()
                with torch.no_grad():
                    v = float(torch.sqrt(((fwd(net, kout, xva, Jva) - yva) ** 2).mean()))
                net.train()
                if v < best:
                    best, best_step = v, step; best_state = {k: t.clone() for k, t in net.state_dict().items()}
                if step - best_step >= patience or step == a.steps:
                    break
            b = torch.randint(0, ytr.shape[0], (64,), generator=g, device=DEV)
            loss = torch.sqrt(((fwd(net, kout, xtr[b], None if Jtr is None else Jtr[b]) - ytr[b]) ** 2).mean())
            if a.mode == "syn":
                xs, ys = syn_batch(S, gf, kin, kout, yseed, 64, g)
                loss = loss + a.wsyn * torch.sqrt(((fwd(net, kout, xs) - ys) ** 2).mean())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        net.load_state_dict(best_state); net.eval()
        with torch.no_grad():
            pv = fwd(net, kout, xva, Jva).cpu().numpy()
        torch.save(dict(state=best_state, exp=a.exp, task=a.task, mode=a.mode, feats=fe.state(), stub=stub, d_in=xtr.shape[1], widths=a.widths, wsyn=a.wsyn, jit=a.jit), os.path.join(TD, nm + ".pt"))
        np.save(os.path.join(TD, nm + "_val.npy"), pv.astype(np.float32))
        W.jdump(dict(name=nm, exp=a.exp, task=a.task, mode=a.mode, h=h, best_step=best_step, val_rmse=best, minutes=(time.time() - t0) / 60), os.path.join(TD, nm + ".json"))
        print(f"[{nm}] val rmse {best:.5f} at step {best_step} | {(time.time() - t0) / 60:.1f} min", flush=True)
        del net, opt; torch.cuda.empty_cache()


@torch.no_grad()
def predict(nm, E, lab):
    ck = torch.load(os.path.join(TD, nm + ".pt"), map_location=DEV, weights_only=False)
    kin, kout = SPEC[ck["task"]]
    fe = HD.Feats.from_state(ck["feats"])
    jit = bool(ck.get("jit")); J = jit_map(lab["spec"]) if jit else None
    net = build(E, kout, ck["d_in"], ck["stub"], ck.get("widths"), jit); net.load_state_dict(ck["state"]); net.eval()
    x = inputs(E, fe, kin, lab)
    return np.concatenate([fwd(net, kout, x[a:a + 512], None if J is None else J[a:a + 512]).cpu().numpy() for a in range(0, x.shape[0], 512)])


if __name__ == "__main__":
    main()
