"""v5 reference: LL^T (k = 82) + exact seed-exchange symmetry, from the train-mean map, trained on
the 2,989 NON-BAND cases, selected on the non-band val cases only.  No case index.

    python src/v5_ref.py --seeds 0 1 2               # reference (no index)
    python src/v5_ref.py --seeds 0 1 2 --drift       # spare item 3: index only through an 8-knot spline g(n)
--drift: the case index n enters only as g(n) = B(n) W, B = clamped cubic B-spline basis with 8
coefficients over 0..60000, W (8 x 4) learned; g(n) is appended to the seed features (both seed
orders of the symmetric net share it).  Reported separately from the no-index results.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
from v5_common import V5, CK5, DEV
from v4_p1 import LLT, SymNet, feats, mean_init, rmse, P
from physics import bspline_basis

torch.backends.cuda.matmul.allow_tf32 = False
N_KNOT, D_G = 8, 4


class DriftNet(nn.Module):
    """x = [feat(seeds) (6), feat(swapped seeds) (6), B(n) (8)] -> symmetric LL^T with g(n) = B(n) W."""

    def __init__(self, core, drift):
        super().__init__()
        self.core, self.drift = core, drift
        if drift:
            self.W = nn.Parameter(0.1 * torch.randn(N_KNOT, D_G))

    def forward(self, x):
        a, b = x[:, :6], x[:, 6:12]
        if self.drift:
            g = x[:, 12:] @ self.W
            a, b = torch.cat([a, g], 1), torch.cat([b, g], 1)
        s1, m1 = self.core(a); s2, m2 = self.core(b)
        return 0.5 * (s1 + s2), 0.5 * (m1 + m2)


def make_x(seeds, idx, mu, sd):
    f1 = feats(seeds, mu, sd); f2 = feats(seeds[:, [1, 0, 3, 2]], mu, sd)
    B = torch.as_tensor(bspline_basis(idx.cpu().numpy(), N_KNOT, 0.0, 60000.0), dtype=torch.float32, device=seeds.device)
    return torch.cat([f1, f2, B], 1)


def build(drift, tr, k=82):
    L0, s0 = mean_init(tr, k)
    core = LLT(d_in=6 + (D_G if drift else 0), k=k, L0=L0, s0=s0)
    return DriftNet(core, drift).to(DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--drift", action="store_true")
    ap.add_argument("--train", default="train"); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--eval-every", type=int, default=250)
    a = ap.parse_args()
    D = C.V5Data()
    tr = D.torch(a.train); va = D.torch("val_nb")
    mean = D.train_mean(a.train)
    mu = tr["seeds"][:, :2].mean().repeat(2); sd = tr["seeds"][:, :2].std().repeat(2)
    Xtr, Xva = make_x(tr["seeds"], tr["idx"], mu, sd), make_x(va["seeds"], va["idx"], mu, sd)
    for s in a.seeds:
        name = f"llt{'_drift' if a.drift else ''}{'' if a.train == 'train' else '_' + a.train}_s{s}"
        out = os.path.join(V5, "ref", name); os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "final.json")):
            print(name, "done"); continue
        torch.manual_seed(s)
        net = build(a.drift, tr)
        g = torch.Generator(device=DEV).manual_seed(s + 1)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        best, best_state, hist, t0 = 1e9, None, [], time.time()
        for step in range(a.steps + 1):
            if step % a.eval_every == 0 or step == a.steps:
                net.eval()
                with torch.no_grad():
                    ps, pm = net(Xva)
                    vs, vm = rmse(ps, va["spec"]).item(), rmse(pm, va["map"]).item()
                net.train()
                hist.append(dict(step=step, val_spec=vs, val_map=vm))
                if vs + vm < best:
                    best = vs + vm; best_state = {k: v.clone() for k, v in net.state_dict().items()}; best_step = step
                if step % (a.eval_every * 20) == 0 or step == a.steps:
                    print(f"  [{name}] step {step} val_nb spec {vs:.4f} map {vm:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if step == a.steps:
                break
            b = torch.randint(0, Xtr.shape[0], (a.bs,), generator=g, device=DEV)
            ps, pm = net(Xtr[b])
            loss = rmse(ps, tr["spec"][b]) + rmse(pm, tr["map"][b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        net.load_state_dict(best_state); net.eval()
        with torch.no_grad():
            ps, pm = net(Xva)
        pc = C.per_case(ps, pm, va["spec"], va["map"], mean["spec"], mean["map"])
        met = C.summarize(pc)
        torch.save(dict(state=net.state_dict(), mu=mu.cpu(), sd=sd.cpu(), drift=a.drift, train=a.train), os.path.join(CK5, f"ref_{name}.pt"))
        C.jdump(dict(name=name, kind="llt_k82_sym" + ("_drift" if a.drift else ""), seed=s, steps=a.steps, bs=a.bs, n_train=int(Xtr.shape[0]),
                     best_step=best_step, minutes=(time.time() - t0) / 60, val_nb=met, hist=hist), os.path.join(out, "final.json"))
        print(f"[{name}] VAL(non-band, {met['n']}) spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} skill {met['map_skill']:.3f} "
              f"valid {met['map_valid_frac']:.2f} best step {best_step} | {(time.time() - t0) / 60:.1f} min", flush=True)
        del net; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
