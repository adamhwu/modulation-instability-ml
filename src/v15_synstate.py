"""v15 synthetic data with ONE acquisition state per case, applied inside the physics to every shot.

    python src/v15_synstate.py --exp 2 --name s2a --n 16000          (GPU queue job)
    python src/v15_synstate.py --exp 4 --name s4a --n 12000 --phys P4a
Each synthetic case = the clean physics (2-seed: v9 L1_s0 with drift at the training average; 4-seed: v15 P4 network)
run at random seeds with its own acquisition state, drawn once per case and shared by all 1,024 shots, so the mean
spectrum and the correlation map of a case come from the same shots and the same state (v14's synthetic data added a
residual of another case and broke this link):
  pump power      x (1 + z0)            z0 ~ N(0, s_pump)        (inside the propagation)
  seed power      + z1 dB               z1 ~ N(0, s_seed)
  input noise     + z2 dB               z2 ~ N(0, s_noise)
  trace offset    + d0 px               d0 ~ N(0, s_off)         (inside the detector, added to every shot's shift)
  detector gain   x exp(g)              g  ~ N(0, s_gain)        (before the detector noise)
Prior widths: s_pump 0.05, s_seed 1 dB, s_noise 1.5 dB, s_off 0.5 px, s_gain 0.05 (from v7-v11 findings: per-acquisition
offset 0.3-0.65 px, pump drift of several %), all multiplied by one factor kappa.  kappa is set by a pilot on 256
training seeds so that RMS(synthetic - clean physics) of the SPECTRUM equals RMS(measured - clean physics) on the same
real cases of the rung (no case index is used; only the rung's own real data).
Seeds: 2-seed = v14 sampler (uniform wavelengths, 15% with a band-range seed, uniform phases); 4-seed = uniform.
Output: CA15/synstate_<name>.npz with spec (n,82), umap (n,3321) float16 (strict upper triangle of (rho+1)/2), seeds, state.
"""
import os, sys, time, math, types, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_common as C6
import v13_common as V
import v14_common as W
import v15_common as U
from v5_common import DEV

IU = np.triu_indices(82, 1)
PRIOR = dict(pump=0.05, seed=1.0, noise=1.5, off=0.5, gain=0.05)


def detect_state(self, Af, idx, xi):
    """MRModelV7._detect with a per-case trace offset (self._doff, px) and gain factor (self._dgain)."""
    js = self.jitter_sigmas()
    base, N = self.base, self.cfg.N
    P = base.det_lam.shape[0]
    sc = base.gain(idx) * math.exp(-base.alpha * self.cfg.L)
    if getattr(self, "fine_g", None) is not None:
        sc = sc * torch.exp(self._bfine(idx) @ self.fine_g).to(sc.dtype)
    if self._dgain is not None:
        sc = sc * self._dgain.to(sc.dtype)
    S = base.detect(Af) * sc[:, None, None]
    e1 = (xi[:, N + 1].imag * math.sqrt(2.0)).to(S.dtype); e2 = (xi[:, N + 2].imag * math.sqrt(2.0)).to(S.dtype)
    pos = torch.arange(P, device=S.device, dtype=S.dtype)
    far = (P - 1 - pos) / (P - 1)
    d = js[0] * e1[:, None] + js[1] * e2[:, None] * far[None]
    if getattr(self, "jit_u", None) is not None:
        u = 0.5 * torch.erf((xi[:, N + 3].imag * math.sqrt(2.0)).to(S.dtype) / math.sqrt(2.0))
        d = d + torch.exp(self.jit_u) * u[:, None]
    x = (pos[None] + d)[None].expand(S.shape[0], -1, -1)                                   # (B, M, P)
    if self._doff is not None:
        x = x + self._doff.to(S.dtype)[:, None, None]
    x = x.clamp(0, P - 1)
    i0 = x.detach().floor().clamp(max=P - 2).long(); f = x - i0
    S = torch.gather(S, 2, i0) * (1 - f) + torch.gather(S, 2, i0 + 1) * f
    if getattr(self, "det_k", None) is not None:
        k = self.det_k.clone(); k[4] = k[4] + 1.0; k = (k / k.sum()).to(S.dtype)
        Sp = torch.nn.functional.pad(S.reshape(-1, 1, P), (4, 4), mode="replicate")
        S = torch.nn.functional.conv1d(Sp, k.view(1, 1, 9)).view(S.shape)
    return S + torch.exp(base.log_det_noise) * (xi[:, N:N + P].real * math.sqrt(2.0))[None]


def setup(model):
    assert model.jitter_sigmas() is not None
    model.latent_on = True; model._doff = None; model._dgain = None
    model._detect = types.MethodType(detect_state, model)
    return model


@torch.no_grad()
def simulate(model, seeds, kappa, rng_seed, nb0, B=8, state=True, log=None):
    """seeds (n, 2 ns) numpy -> spec (n,82), map (n,82,82) float16, state (n,5)."""
    n = len(seeds); g = torch.Generator().manual_seed(rng_seed)
    zz = torch.randn(n, 5, generator=g) * (kappa if state else 0.0)
    sd = torch.as_tensor(seeds, dtype=torch.float32, device=DEV); ix = torch.zeros(B, dtype=torch.float32, device=DEV)
    S_, M_ = [], []; t0 = time.time()
    for a in range(0, n, B):
        zb = zz[a:a + B].to(DEV); b = zb.shape[0]
        z = torch.stack([zb[:, 0] * PRIOR["pump"], zb[:, 1] * PRIOR["seed"], zb[:, 2] * PRIOR["noise"], torch.zeros(b, device=DEV)], 1)
        model._doff = zb[:, 3] * PRIOR["off"]; model._dgain = torch.exp(zb[:, 4] * PRIOR["gain"])
        bank = model.draw_bank(C6.SHOTS, torch.Generator().manual_seed(nb0 + a // B))
        o = model(sd[a:a + B], ix[:b], bank, z=z, use_ckpt=False)
        S_.append(o["spec"].float().cpu().numpy()); M_.append(o["map"].float().cpu().numpy().astype(np.float16))
        if log and (a // B) % 250 == 0:
            print(f"[{log}] {a}/{n} | {(time.time() - t0) / 60:.1f} min", flush=True)
    model._doff = None; model._dgain = None
    return np.concatenate(S_), np.concatenate(M_), zz.numpy()


def seeds4(n, seed, lam_min, lam_max):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.uniform(lam_min, lam_max, (n, 4)), rng.uniform(0, 2 * np.pi, (n, 4))], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--phys", default=None); ap.add_argument("--budget", default="R6k"); ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--kappa", type=float, default=None); ap.add_argument("--pilot", type=int, default=256)
    a = ap.parse_args()
    out = os.path.join(U.CA15, f"synstate_{a.name}.npz")
    if os.path.exists(out):
        print("exists"); return
    E = U.Exp(a.exp); D2 = V.get_data() if a.exp == 4 else E.D
    if a.exp == 2:
        model, _ = W.clean_physics(a.phys or "L1_s0", D2)
        import v15_phys as P15
        clean = P15.load(a.phys or "L1_s0", a.budget)
    else:
        import v15_phys4 as P4
        model = P4.load_model(a.phys or "P4a", D2); clean = P4.load(a.phys or "P4a", a.budget)
    model.eval(); setup(model)
    rms = lambda x: float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))
    info = dict(prior=PRIOR, name=a.name, exp=a.exp, n=a.n)
    kappa = a.kappa
    lab = E.labels(a.budget); npi = a.pilot
    assert np.array_equal(clean["idx"], lab["idx"])
    real_s = rms(lab["spec"][:npi] - clean["spec"][:npi]); real_m = rms(lab["map"][:npi] - clean["map"][:npi].astype(np.float32))
    info.update(real_res_spec=real_s, real_res_map=real_m)
    if kappa is None:
        kappa = 1.0
        for it in range(2):
            ps, pm, _ = simulate(model, lab["seeds"][:npi], kappa, 4100 + it, 90000 + 100 * it)
            syn_s = rms(ps - clean["spec"][:npi]); syn_m = rms(pm.astype(np.float32) - clean["map"][:npi].astype(np.float32))
            print(f"pilot {it}: kappa {kappa:.3f} | residual vs clean physics: spec syn {syn_s:.4f} real {real_s:.4f} | map syn {syn_m:.4f} real {real_m:.4f}", flush=True)
            info[f"pilot{it}"] = dict(kappa=kappa, syn_res_spec=syn_s, syn_res_map=syn_m)
            if it == 0:
                p0, m0, _ = simulate(model, lab["seeds"][:npi], 0.0, 4100, 95000, state=False)       # Monte Carlo floor (no state)
                mc_s = rms(p0 - clean["spec"][:npi]); info["mc_res_spec"] = mc_s; info["mc_res_map"] = rms(m0.astype(np.float32) - clean["map"][:npi].astype(np.float32))
                want = max(real_s ** 2 - mc_s ** 2, 1e-8); have = max(syn_s ** 2 - mc_s ** 2, 1e-8)
                kappa = float(np.clip(kappa * math.sqrt(want / have), 0.4, 2.5))
    info["kappa"] = kappa
    seeds = W.syn_seeds(a.n, 1600 + a.chunk, E.K["lam_min"], E.K["lam_max"]) if a.exp == 2 else seeds4(a.n, 1650 + a.chunk, E.K["lam_min"], E.K["lam_max"])
    t0 = time.time()
    ps, pm, zz = simulate(model, seeds, kappa, 4200 + a.chunk, 100000 + 5000 * a.chunk, log=a.name)
    np.savez(out + ".tmp.npz", spec=ps.astype(np.float32), umap=pm[:, IU[0], IU[1]], seeds=seeds, state=zz, kappa=kappa); os.replace(out + ".tmp.npz", out)
    info["minutes"] = (time.time() - t0) / 60
    U.jdump(info, os.path.join(U.V15, f"synstate_{a.name}.json"))
    print("done", info, flush=True)


if __name__ == "__main__":
    main()
