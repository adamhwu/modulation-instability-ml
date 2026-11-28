"""v2 mechanistic diagnostic for the DEL experiment (val inputs only).

For a trained model, measures
  (1) finite-time Lyapunov growth of the unrolled network: propagate the input field A0 and
      A0 + d (|d| = 1e-4 |A0|, random complex) and record log(|U_k(A0+d) - U_k(A0)| / |d|)
      layer by layer (in-band, i.e. +-12 nm around the pump);
  (2) the gradient norm of the training loss at FIXED parameters over fresh minibatches /
      noise draws (landscape roughness, independent of the optimiser trajectory).
    MI_RES=results_v2 python src/lyapunov.py NAME [NAME ...]   (or 'base' for v1 A + fixed axis)
Writes results_v2/lyapunov.json (merged).
"""
import os, sys, json, math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset
from train import draw_xi, rmse, RES, DEV

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name, ds):
    if name == "base":
        cfgd = json.load(open(os.path.join(RES, "Cnone_s0", "config.json")))["cfg"]
        m = MIModel(PhysConfig(**cfgd), ds.wl, "C", DEV)
        src = torch.load(os.path.join(ROOT, "results", "checkpoints", "A_best.pt"), map_location=DEV, weights_only=False)
        m.load_state_dict(src["model"], strict=False)
        with torch.no_grad():
            m.det_shift.fill_(cfgd["det_shift_init"])
        return m
    base, _, which = name.partition(":")          # "NAME" = best-val state, "NAME:last" = end of training
    cfgd = json.load(open(os.path.join(RES, base, "config.json")))
    m = MIModel(PhysConfig(**cfgd["cfg"]), ds.wl, cfgd["variant"], DEV)
    f = f"{base}.pt" if which == "last" else f"{base}_best.pt"
    m.load_state_dict(torch.load(os.path.join(RES, "checkpoints", f), map_location=DEV,
                                 weights_only=False)["model"])
    return m


@torch.no_grad()
def ftle(m, va, n_cases=8, shots=16, rel=1e-4, seed=0):
    N = m.cfg.N
    gen = torch.Generator().manual_seed(seed)
    xi = draw_xi(shots, N, gen)
    seeds, idx = va["seeds"][:n_cases], va["idx"][:n_cases]
    pd = m.pump_drift(idx)
    zeta = xi[:, N].imag * math.sqrt(2.0)
    A0 = m.input_field(seeds, xi[:, :N], zeta)
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    d = torch.complex(torch.randn(A0.shape, generator=g, device=DEV), torch.randn(A0.shape, generator=g, device=DEV))
    d = d / d.abs().pow(2).sum(-1, keepdim=True).sqrt() * rel * A0.abs().pow(2).sum(-1, keepdim=True).sqrt()
    _, U0, _ = m.propagate(A0, n_traj=shots, use_ckpt=False, pd=pd)
    _, U1, _ = m.propagate(A0 + d, n_traj=shots, use_ckpt=False, pd=pd)
    b = m.band_idx
    dn = (U1 - U0).index_select(-1, b).abs().pow(2).sum(-1).sqrt()          # (K,B,S)
    d0 = d.index_select(-1, b).abs().pow(2).sum(-1).sqrt()[None]            # (1,B,S)
    lg = torch.log(dn / d0).mean((1, 2)).cpu().numpy()                      # (K,)
    return lg


def grad_rough(m, tr, n_batches=12, B=4, seed=5):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n_batches):
        xi = draw_xi(256, m.cfg.N, gen)
        bi = torch.randint(0, tr["seeds"].shape[0], (B,), generator=gen).to(DEV)
        m.zero_grad(set_to_none=True)
        o = m(tr["seeds"][bi], tr["idx"][bi], xi)
        loss = rmse(o["spec"], tr["spec"][bi]) + rmse(o["map"], tr["map"][bi])
        loss.backward()
        sq = sum(float(p.grad.norm()) ** 2 for p in m.parameters() if p.grad is not None)
        out.append(math.sqrt(sq))
    return out


def main(names):
    ds = Dataset()
    va, tr = ds.torch_split("val", DEV), ds.torch_split("train", DEV)
    path = os.path.join(RES, "lyapunov.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for n in names:
        m = load(n, ds)
        lg = ftle(m, va)
        gr = grad_rough(m, tr)
        res[n] = dict(log_growth_per_layer=lg.tolist(), log_growth_final=float(lg[-1]),
                      ftle_per_km=float(lg[-1] / m.cfg.L), grad_norm_fixed_params=gr,
                      grad_median=float(np.median(gr)), grad_max=float(np.max(gr)))
        print(f"{n}: log-growth {lg[-1]:.2f} (FTLE {lg[-1]/m.cfg.L:.1f}/km), fixed-param |g| median "
              f"{np.median(gr):.3g} max {np.max(gr):.3g}", flush=True)
        json.dump(res, open(path, "w"), indent=1)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
