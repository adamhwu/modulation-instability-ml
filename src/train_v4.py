"""v4 Monte Carlo trainer for P3 (regime fix), P4 (layer spacing), P5 (multi-scale DEL).

    python src/train_v4.py --name P3a --steps 1200
    python src/train_v4.py --name P3b --cond prior --steps 1200
    python src/train_v4.py --name P3c --cond prior_seed --steps 1200
    python src/train_v4.py --name P4c --layers 77 --spacing adaptive --steps 1200
    python src/train_v4.py --name P5b --del-scales 1,2,4 --steps 1200
Common: init v2 ABC seed 0 (or --init <v4 checkpoint>), 300 train cases, 512 Monte Carlo shots,
batch 4, v3 stability settings (DEL lambda 0.1 in the MI band with gamma*P0 FIXED at the
reference in the Hamiltonian + a gamma*P0 prior), per-tensor clip 1, cosine LR decay over the last
30% of the step budget.  Best state by val (512 shots) spec+map; final val at 1,024 shots.
Checkpoint every 10 min; re-running the same command resumes.  Val only.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C
from v4_common import V2, V4, CK4, DEV, GP0_REF, GP0_PRIOR_SIGMA
from physics import MIModel, PhysConfig, bspline_basis
from data import Dataset
from train import LR, CLIP, atomic_save, draw_xi, rmse, evaluate, Logger

H_J_S = 6.62607015e-34; C_M_S = 299792458.0
ASE_BAND = (1544.5, 1557.5)
PRIOR_ASE_DB, PRIOR_WHITE_DB, PRIOR_NOISE_SIG_DB = 20.0, 10.0, 10.0      # 100 / 10 photons per bin
SEED_LO, SEED_HI, N_SEED_KNOTS = 1551.3, 1556.3, 8
SEED_POW_SIG_DB, SEED_PHI_SIG = 6.0, math.pi / 4
PRIOR_W = 1e-2                                                           # same weight convention as the v3 gamma*P0 prior
EVAL_SHOTS, FINAL_SHOTS = 512, 1024


class MIModelV4(MIModel):
    """MIModel + optional learnable seed corrections (P3 c): per-seed power spline (dB) and phase
    error spline (rad) over the seed range 1551.3-1556.3 nm."""

    def __init__(self, cfg, det_lam, variant="ABC", device=DEV, seed_corr=False):
        super().__init__(cfg, det_lam, variant, device)
        self.seed_corr = seed_corr
        if seed_corr:
            self.seed_pow_coef = nn.Parameter(torch.zeros(N_SEED_KNOTS, device=device))
            self.seed_phi_coef = nn.Parameter(torch.zeros(N_SEED_KNOTS, device=device))

    def _Bseed(self, lam_s):
        B = bspline_basis(lam_s.detach().cpu().numpy().ravel(), N_SEED_KNOTS, SEED_LO, SEED_HI)
        return torch.as_tensor(B, dtype=self.rdtype, device=lam_s.device)

    def input_field(self, seeds, xi, zeta=None):
        if not self.seed_corr:
            return super().input_field(seeds, xi, zeta)
        Bs = self._Bseed(seeds[:, :2])
        dpow = (Bs @ self.seed_pow_coef).view(-1, 2)
        dphi = (Bs @ self.seed_phi_coef).view(-1, 2)
        sd = torch.cat([seeds[:, :2], seeds[:, 2:4] + dphi], 1)
        # seed amplitude scale: evaluate the base field with and without seeds to isolate them
        base0 = super().input_field(sd, xi, zeta)
        cfg = self.cfg; t = self.t
        env_s = torch.exp(-2 * math.log(2) * t ** 2 / cfg.seed_fwhm ** 2)
        f0 = 299792.458 / cfg.lam0
        Om_s = 2 * math.pi * (299792.458 / sd[:, :2] - f0)
        amp_s = torch.sqrt(self.seed_level(sd[:, :2]))
        phase = -Om_s[:, :, None] * t[None, None, :] + sd[:, 2:4, None]
        seedf = (amp_s[:, :, None] * env_s[None, None, :]) * torch.exp(1j * phase.to(self.rdtype))
        fac = (10 ** (dpow / 20) - 1)                                       # extra amplitude factor
        extra = torch.fft.fft((fac[:, :, None] * seedf).sum(1), norm="ortho")
        return base0 + extra[:, None, :]

    def param_groups(self):
        g = super().param_groups()
        if self.seed_corr:
            g["calib"] = g["calib"] + [self.seed_pow_coef, self.seed_phi_coef]
        return g


def noise_levels_db(m):
    """10 log10(mean photons per 10 GHz bin) inside / outside the experimental ASE filter band."""
    P0 = m.gP0() / m.cfg.gamma
    S = m.noise_psd()
    lam = m.lam
    hnu = H_J_S * C_M_S / (lam * 1e-9)
    ph = S * P0 * m.dt * 1e-12 / hnu
    ase = (lam >= ASE_BAND[0]) & (lam <= ASE_BAND[1])
    return 10 * torch.log10(ph[ase].mean()), 10 * torch.log10(ph[~ase].mean())


def regime_penalty(m, cond):
    p = {}
    if cond in ("prior", "prior_seed"):
        a, w = noise_levels_db(m)
        p["noise_prior"] = PRIOR_W * (((a - PRIOR_ASE_DB) / PRIOR_NOISE_SIG_DB) ** 2 + ((w - PRIOR_WHITE_DB) / PRIOR_NOISE_SIG_DB) ** 2)
    if cond == "prior_seed":
        p["seed_prior"] = PRIOR_W * (((m.seed_pow_coef / SEED_POW_SIG_DB) ** 2).sum() + ((m.seed_phi_coef / SEED_PHI_SIG) ** 2).sum())
    return p


# ------------------------------------------------------------------- P4: resampled grid
class Resampled(nn.Module):
    """Coarse-grid model on top of a 154-layer base m.  New layer j spans [z_j, z_{j+1}]:
    dispersion exp(i K_eff(z_mid) dz_j) (exact at any step), Kerr phase g(z_mid) dz_j |A|^2,
    free log-filters and branch log-factors of the base layers it covers, weighted by overlap
    fraction O_ji (so the learned corrections are integrated over the same distance).  No layer is
    skipped: every coarse layer is a merged, still-trained step (user note 19:27).
    spacing: 'uniform' | 'adaptive' (equidistribute sqrt(step-doubling surprise)) | 'learn'
    (monotone: dz = L softplus(B(s) c) / sum, initialised from 'adaptive')."""

    def __init__(self, m, J, spacing, prof=None):
        super().__init__()
        self.m = m
        self.J, self.spacing = J, spacing
        L = m.cfg.L
        if spacing == "uniform":
            zb = np.linspace(0, L, J + 1)
        else:
            zp = np.asarray(prof["z_m"]) / 1000.0
            sp = np.asarray(prof["rel_band"])
            zz = np.linspace(0, L, 4001)
            dens = np.sqrt(np.interp(zz, zp, sp))                             # layers per km ~ sqrt(surprise)
            Fz = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(zz))]); Fz /= Fz[-1]
            zb = np.interp(np.linspace(0, 1, J + 1), Fz, zz)
        self.register_buffer("zb0", torch.tensor(zb, dtype=m.rdtype, device=m.t.device), persistent=False)
        if spacing == "learn":
            s = (np.arange(J) + 0.5) / J
            self.register_buffer("Bs", torch.tensor(bspline_basis(s, 12, 0.0, 1.0), dtype=m.rdtype, device=m.t.device), persistent=False)
            dz0 = np.diff(zb) * J / L                                         # ~1
            y = np.log(np.expm1(np.clip(dz0, 1e-3, None)))                    # softplus^-1
            c, *_ = np.linalg.lstsq(bspline_basis(s, 12, 0.0, 1.0), y, rcond=None)
            self.spc = nn.Parameter(torch.tensor(c, dtype=m.rdtype, device=m.t.device))

    def zgrid(self):
        if self.spacing != "learn":
            return self.zb0
        w = F.softplus(self.Bs @ self.spc)
        dz = self.m.cfg.L * w / w.sum()
        return torch.cat([dz.new_zeros(1), torch.cumsum(dz, 0)])

    def layer_ops(self):
        m = self.m
        zb = self.zgrid()
        z0, z1 = zb[:-1], zb[1:]
        dzj = z1 - z0
        zm = 0.5 * (z0 + z1)
        i = torch.arange(m.K, device=zb.device, dtype=zb.dtype)
        lo, hi = i * m.dz, (i + 1) * m.dz
        O = torch.clamp(torch.minimum(z1[:, None], hi[None]) - torch.maximum(z0[:, None], lo[None]), min=0) / m.dz   # (J,K)
        Bz = torch.as_tensor(bspline_basis(zm.detach().cpu().numpy(), m.cfg.n_z_knots, 0.0, m.cfg.L), dtype=m.rdtype, device=zb.device)
        Keff = m.Knom[None, :] + (Bz @ m.disp_corr) @ m.disp_basis            # (J,N)
        cr, ci = m.free_logH()
        logH = torch.complex(O @ cr, Keff * dzj[:, None] + O @ ci)
        att = torch.exp(-m.alpha * zm)
        gfac = 1 + Bz @ m.gamma_corr
        rho = (O @ m.c_rho) / O.sum(1).clamp_min(1e-9)
        g = m.gP0() * att * gfac * torch.exp(rho)                             # (J,) gamma P0 per km
        gref = GP0_REF * att * gfac
        return dict(zb=zb, dz=dzj, O=O, logH=logH, g=g, gref=gref, Keff=Keff)

    def _seg(self, Af, j0, j1, H, gdz, O, n_traj):
        m = self.m
        traj = []
        for j in range(j0, j1):
            Af = Af * H[j]
            A = torch.fft.ifft(Af, norm="ortho")
            A = A * torch.exp(1j * gdz[:, j, None, None] * (A.real ** 2 + A.imag ** 2))
            Af = torch.fft.fft(A, norm="ortho")
            idx = torch.nonzero(O[j, m.k_switch:] > 0).ravel()
            if len(idx):
                Ab = Af.index_select(-1, m.band_idx)
                x = F.layer_norm(torch.log(Ab.real ** 2 + Ab.imag ** 2 + 1e-8), (m.nb,))
                lf = 0
                for ii in idx.tolist():
                    a, b = m.branches[ii](x).chunk(2, -1)
                    lf = lf + O[j, m.k_switch + ii] * torch.complex(m.cfg.b_amp * torch.tanh(a), b)
                Af = Af.index_copy(-1, m.band_idx, Ab * torch.exp(lf))
            if n_traj:
                traj.append(Af[:, :n_traj])
        return Af, (torch.stack(traj, 0) if n_traj else Af.new_zeros(()))

    def propagate(self, Af, n_traj=0, use_ckpt=True, pd=None, ops=None):
        ops = ops or self.layer_ops()
        H = torch.exp(ops["logH"])
        g = ops["g"][None, :] * (pd[:, None] if pd is not None else 1.0)
        gdz = g * ops["dz"][None, :]
        if gdz.shape[0] != Af.shape[0]:
            gdz = gdz.expand(Af.shape[0], -1)
        trajs = []
        seg = 6
        for j0 in range(0, self.J, seg):
            j1 = min(j0 + seg, self.J)
            if use_ckpt and torch.is_grad_enabled():
                Af, tr = checkpoint(self._seg, Af, j0, j1, H, gdz, ops["O"], n_traj, use_reentrant=False)
            else:
                Af, tr = self._seg(Af, j0, j1, H, gdz, ops["O"], n_traj)
            if n_traj:
                trajs.append(tr)
        traj = None
        if n_traj:
            traj = torch.cat(trajs, 0) * torch.exp(0.5 * ops["logH"])[:, None, None, :]
        return Af, traj, ops["logH"]

    # delegate what lyapunov.ftle / evaluate need
    @property
    def cfg(self):
        return self.m.cfg

    @property
    def band_idx(self):
        return self.m.band_idx

    def input_field(self, *a, **k):
        return self.m.input_field(*a, **k)

    def pump_drift(self, idx):
        return self.m.pump_drift(idx)

    def gP0(self):
        return self.m.gP0()

    def pjit(self):
        return self.m.pjit()

    def forward(self, seeds, idx, xi, n_traj=0, use_ckpt=True):
        m = self.m
        N = m.cfg.N; P = m.det_lam.shape[0]
        pd = m.pump_drift(idx)
        zeta = xi[:, N].imag * math.sqrt(2.0) if xi.shape[1] > N else None
        A0 = m.input_field(seeds, xi[:, :N], zeta)
        ops = self.layer_ops()
        Af, traj, logH = self.propagate(A0, n_traj=n_traj, use_ckpt=use_ckpt, pd=pd, ops=ops)
        S = m.detect(Af) * (m.gain(idx) * math.exp(-m.alpha * m.cfg.L))[:, None, None]
        if xi.shape[1] >= N + P:
            S = S + torch.exp(m.log_det_noise) * (xi[:, N:N + P].real * math.sqrt(2.0))[None]
        from physics import shot_stats
        mean, rmap = shot_stats(S)
        out = dict(spec=mean + m.bg, map=rmap, pd=pd, ops=ops)
        if n_traj:
            U0 = A0[:, :n_traj] * torch.exp(0.5 * logH[0])
            out["U"] = torch.cat([U0[None], traj], 0)
        return out


def del_loss(model, o, scales, gref_fixed=True):
    """Weighted DEL residual(s), lambda_s = 0.1/s (P5), fixed-reference gamma*P0."""
    if isinstance(model, Resampled):
        ops = o["ops"]
        r = C.del_general(o["U"], ops["dz"], ops["Keff"], ops["gref"], o["pd"], model.m.band_idx)
        return 0.1 * r, {"r1": float(r.detach())}
    tot, info = C.del_multiscale(model, o["U"], o["pd"], scales=scales)
    return tot, info


def build_model(a, ds):
    cfgd = json.load(open(os.path.join(V2, "ABC_s0", "config.json")))["cfg"]
    if a.cond == "prior" or a.cond == "prior_seed" or a.jit_cap:
        cfgd = dict(cfgd, pump_jitter_max=0.01)
    m = MIModelV4(PhysConfig(**cfgd), ds.wl, "ABC", DEV, seed_corr=(a.cond == "prior_seed" or a.seed_corr))
    src = a.init or os.path.join(V2, "checkpoints", "ABC_s0_best.pt")
    sd = torch.load(src, map_location=DEV, weights_only=False)["model"]
    sd = {k[2:] if k.startswith("m.") else k: v for k, v in sd.items() if not k.startswith("spc")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    model = m
    if a.layers != m.K:
        prof = json.load(open(os.path.join(V4, "p0b_profiles.json")))["step_doubling"]
        model = Resampled(m, a.layers, a.spacing, prof)
    return model, m, cfgd, (missing, unexpected)


def make_opt(model, m):
    groups = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = n.split(".")[-1] if n.startswith("m.") else n.split(".")[0]
        base = n[2:] if n.startswith("m.") else n
        k0 = base.split(".")[0]
        if k0 == "branches":
            lr = LR["branch"]
        elif k0 in LR:
            lr = LR[k0]
        elif k0 == "seed_pow_coef":
            lr = 0.03
        elif k0 == "seed_phi_coef":
            lr = 0.02
        elif k0 == "spc":
            lr = 1e-2
        else:
            raise KeyError(n)
        groups.append(dict(params=[p], lr=lr, base_lr=lr, name=n))
    return torch.optim.Adam(groups, betas=(0.9, 0.99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cond", default="control", choices=["control", "prior", "prior_seed"])
    ap.add_argument("--layers", type=int, default=154)
    ap.add_argument("--spacing", default="uniform", choices=["uniform", "adaptive", "learn"])
    ap.add_argument("--del-scales", default="1")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--B", type=int, default=4); ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--init", default=None); ap.add_argument("--seed-corr", action="store_true")
    ap.add_argument("--jit-cap", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=600)
    ap.add_argument("--smoke", action="store_true", help="CPU code test: 4 val cases, 8 shots")
    ap.add_argument("--train-n", type=int, default=0, help="3000 -> the 2,989-case training set")
    ap.add_argument("--freeze-branch", action="store_true")
    a = ap.parse_args()
    global EVAL_SHOTS, FINAL_SHOTS
    if a.smoke:
        EVAL_SHOTS, FINAL_SHOTS = 8, 8
    out = os.path.join(V4, "runs", a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already finished"); return
    log = Logger(os.path.join(out, "log.txt"))
    torch.manual_seed(a.seed)
    ds = Dataset()
    tr = ds.torch_split(ds.big_train(a.train_n) if a.train_n else "train", DEV); va = ds.torch_split("val", DEV)
    if a.smoke:
        va = {k: v[:4] for k, v in va.items()}
    model, m, cfgd, (missing, unexpected) = build_model(a, ds)
    scales = [int(s) for s in a.del_scales.split(",")]
    if a.freeze_branch:
        for p_ in m.branches.parameters():
            p_.requires_grad_(False)
    opt = make_opt(model, m)
    gen = torch.Generator().manual_seed(a.seed + 100)
    state = dict(step=0, elapsed=0.0, hist=[], gn=[], best=float("inf"), best_step=-1, last_ck=0.0, skipped=0, t_step=[])
    ck_path, best_path = os.path.join(CK4, f"{a.name}.pt"), os.path.join(CK4, f"{a.name}_best.pt")

    def save(path):
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state, gen=gen.get_state(), args=vars(a)), path)

    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; gen.set_state(ck["gen"].cpu())
        log(f"[{a.name}] RESUMED at step {state['step']} ({state['elapsed']/60:.1f} min)")
    else:
        log(f"[{a.name}] {vars(a)} | init {a.init or 'v2 ABC_s0_best'} | new params {[k for k in missing if not k.startswith('branches')]} "
            f"| gP0_ref {GP0_REF:.2f} | layers {getattr(model, 'J', m.K)}")
        C.jdump(dict(args=vars(a), cfg=cfgd, gP0_ref=GP0_REF, prior=dict(ase_db=PRIOR_ASE_DB, white_db=PRIOR_WHITE_DB, sig_db=PRIOR_NOISE_SIG_DB,
                     seed_pow_sig_db=SEED_POW_SIG_DB, seed_phi_sig=SEED_PHI_SIG, weight=PRIOR_W)), os.path.join(out, "config.json"))
        if isinstance(model, Resampled):
            with torch.no_grad():
                C.jdump(dict(zb_m=(model.zgrid() * 1000).tolist()), os.path.join(out, "zgrid_init.json"))
    if not state["hist"]:
        ev = evaluate(model, va, n_shots=EVAL_SHOTS)
        state["hist"].append(dict(step=0, val_spec=ev["spec_rmse"], val_map=ev["map_rmse"], gP0=float(m.gP0())))
        log(f"[{a.name}] step 0 | VAL spec {ev['spec_rmse']:.4f} map {ev['map_rmse']:.4f}")
    t0 = time.time() - state["elapsed"]
    xi = None
    run = dict(s=0.0, mp=0.0, d=0.0, n=0)
    params = [p for g in opt.param_groups for p in g["params"]]
    while state["step"] < a.steps and time.time() - t0 < a.max_minutes * 60:
        ts = time.time()
        frac = state["step"] / a.steps
        mult = 1.0 if frac < 0.7 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.7) / 0.3))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        if xi is None or state["step"] % 200 == 0:
            xi = draw_xi(a.shots, m.cfg.N, gen)
        bi = torch.randint(0, tr["seeds"].shape[0], (a.B,), generator=gen).to(DEV)
        o = model(tr["seeds"][bi], tr["idx"][bi], xi, n_traj=16)
        ls, lm = rmse(o["spec"], tr["spec"][bi]), rmse(o["map"], tr["map"][bi])
        dl, dinfo = del_loss(model, o, scales)
        pens = m.correction_penalty()
        pens.update(regime_penalty(m, a.cond))
        loss = ls + lm + sum(pens.values()) + dl
        loss = loss + 1e-6 * sum((p ** 2).sum() for p in m.branches.parameters())
        loss = loss + 1e-2 * ((m.log_gP0 - math.log(GP0_REF)) / GP0_PRIOR_SIGMA) ** 2
        opt.zero_grad(set_to_none=True)
        ok = bool(torch.isfinite(loss)); sq = 0.0
        if ok:
            loss.backward()
            for p in params:
                if p.grad is None:
                    continue
                n_ = p.grad.norm()
                if not torch.isfinite(n_):
                    ok = False; break
                sq += float(n_) ** 2
                if n_ > CLIP:
                    p.grad.mul_(CLIP / n_)
        if ok:
            opt.step()
            run["s"] += ls.item(); run["mp"] += lm.item(); run["d"] += float(dl); run["n"] += 1
        else:
            opt.zero_grad(set_to_none=True); state["skipped"] += 1
        state["gn"].append([state["step"], math.sqrt(sq) if ok else float("nan"), float(ls), float(lm)] + [dinfo.get(f"r{s}", float("nan")) for s in (1, 2, 4)])
        state["step"] += 1
        state["t_step"].append(time.time() - ts)
        el = time.time() - t0; state["elapsed"] = el
        if state["step"] % a.eval_every == 0 or state["step"] >= a.steps:
            ev = evaluate(model, va, n_shots=EVAL_SHOTS)
            tot = ev["spec_rmse"] + ev["map_rmse"]; n = max(run["n"], 1)
            rec = dict(step=state["step"], t_min=el / 60, train_spec=run["s"] / n, train_map=run["mp"] / n, train_del=run["d"] / n,
                       val_spec=ev["spec_rmse"], val_map=ev["map_rmse"], gP0=float(m.gP0()), noise_db=float(m.noise_db),
                       seed_db=float(m.seed_db), pjit=float(m.pjit()), grad_norm=math.sqrt(sq), skipped=state["skipped"])
            with torch.no_grad():
                na, nw = noise_levels_db(m)
                rec["noise_ase_db_photons"], rec["noise_white_db_photons"] = float(na), float(nw)
                if m.seed_corr:
                    rec["seed_pow_coef"] = m.seed_pow_coef.tolist(); rec["seed_phi_coef"] = m.seed_phi_coef.tolist()
                if isinstance(model, Resampled) and model.spacing == "learn":
                    rec["dz_m"] = (torch.diff(model.zgrid()) * 1000).tolist()
            state["hist"].append(rec); run = dict(s=0.0, mp=0.0, d=0.0, n=0)
            if math.isfinite(tot) and tot < state["best"]:
                state["best"], state["best_step"] = tot, state["step"]; save(best_path)
            log(f"[{a.name}] step {state['step']} t={el/60:.1f}m ({np.mean(state['t_step'][-a.eval_every:]):.2f}s/step) | train spec {rec['train_spec']:.4f} "
                f"map {rec['train_map']:.4f} del {rec['train_del']:.2e} | VAL spec {ev['spec_rmse']:.4f} map {ev['map_rmse']:.4f} | gP0 {rec['gP0']:.2f} "
                f"noise ASE {rec['noise_ase_db_photons']:.1f} white {rec['noise_white_db_photons']:.1f} dB(photons/bin) seed {rec['seed_db']:.1f}dB "
                f"pjit {rec['pjit']:.4f} |g| {math.sqrt(sq):.2e}")
            C.jdump(state["hist"], os.path.join(out, "history.json"))
        if el - state["last_ck"] >= 600:
            state["last_ck"] = el; save(ck_path)
    save(ck_path)
    finalize(a, model, m, ds, va, state, out, log)


def finalize(a, model, m, ds, va, state, out, log):
    best_path = os.path.join(CK4, f"{a.name}_best.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEV, weights_only=False)["model"])
    model.eval()
    ref = C.ref_rmse(ds, "val")
    ps, pm = C.mc_predict(model, va["seeds"], va["idx"], FINAL_SHOTS, seed=2024, B=4)
    met = C.all_metrics(ps, pm, va["spec"].cpu().numpy(), va["map"].cpu().numpy(), ref)
    np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=ps, val_map=pm)
    g = np.asarray(state["gn"], dtype=np.float64)
    np.save(os.path.join(out, "gradnorms.npy"), g)
    from lyapunov import ftle
    lg = ftle(model, va)
    fin = dict(name=a.name, args=vars(a), steps=state["step"], best_step=state["best_step"], minutes=state["elapsed"] / 60,
               sec_per_step=float(np.median(state["t_step"])) if state["t_step"] else None, val=met,
               grad=C.grad_stats(g[:, 1]), chaos=float(lg[-1]), skipped=state["skipped"],
               peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None)
    with torch.no_grad():
        fin["learned"] = {k: v for k, v in m.summary().items() if isinstance(v, float)}
        na, nw = noise_levels_db(m)
        fin["noise_ase_db_photons"], fin["noise_white_db_photons"] = float(na), float(nw)
        if m.seed_corr:
            fin["seed_pow_coef_db"] = m.seed_pow_coef.tolist(); fin["seed_phi_coef_rad"] = m.seed_phi_coef.tolist()
        if isinstance(model, Resampled):
            fin["zb_m"] = (model.zgrid() * 1000).tolist()
    # P0 diagnostics for this model
    try:
        fin["diag"] = diagnostics(model, m, ds, va, pm)
    except Exception as e:                                                  # never lose a finished run to a diagnostic
        fin["diag_error"] = repr(e)
    # per-scale DEL residual profiles (10 val cases, 16 shots)
    try:
        xi = draw_xi(16, m.cfg.N, torch.Generator().manual_seed(12))
        with torch.no_grad():
            o = model(va["seeds"][:10], va["idx"][:10], xi, n_traj=16, use_ckpt=False)
        with torch.enable_grad():
            if isinstance(model, Resampled):
                ops = o["ops"]
                r, p = C.del_general(o["U"].detach(), ops["dz"].detach(), ops["Keff"].detach(), ops["gref"].detach(), o["pd"], m.band_idx, per_layer=True)
                fin["del_profile"] = {"coarse": dict(rel=p.cpu().numpy().tolist(), total=float(r))}
            else:
                _, prof = C.del_multiscale(m, o["U"].detach(), o["pd"], scales=(1, 2, 4), per_layer=True)
                fin["del_profile"] = {str(s): dict(rel=np.asarray(prof[s]).tolist(), total=prof[f"r{s}"]) for s in (1, 2, 4)}
    except Exception as e:
        fin["del_profile_error"] = repr(e)
    C.jdump(fin, os.path.join(out, "final.json"))
    log(f"[{a.name}] FINAL best step {state['best_step']}/{state['step']}: VAL spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} "
        f"skill {met['map_skill']:.3f} valid {met['map_valid_frac']:.2f} | grad median {fin['grad']['median']:.3g} >1e3 "
        f"{100 * fin['grad']['frac_gt_1e3']:.1f}% | chaos {fin['chaos']:.2f} | {fin['sec_per_step']:.2f} s/step")


@torch.no_grad()
def diagnostics(model, m, ds, va, pm):
    """P0 diagnostics: case-to-case map variation, phi2 sweep, noise budget."""
    from v4_p0 import noise_budget, offvar
    msk = C.offdiag_mask()
    data_var = offvar(ds.splits["val"]["map"], msk)
    mod_var = offvar(pm, msk)
    rows = []
    dphi = 2 * np.pi * np.arange(8) / 8
    for c in range(min(10, va["seeds"].shape[0])):
        sd = va["seeds"][c:c + 1].repeat(8, 1).clone()
        sd[:, 3] = sd[:, 3] + torch.tensor(dphi, dtype=sd.dtype, device=DEV)
        _, mp = C.mc_predict(model, sd, va["idx"][c:c + 1].repeat(8), FINAL_SHOTS, seed=2024, B=8)
        rows.append(float(mp[:, msk].std(0, ddof=1).mean()))
    nb = noise_budget(m)
    return dict(case_std_model_raw=math.sqrt(mod_var), case_std_data_raw=math.sqrt(data_var),
                case_std_ratio_raw=math.sqrt(mod_var / data_var), phi2_sweep_std=float(np.mean(rows)),
                noise_budget={k: v for k, v in nb.items() if not isinstance(v, list) or len(v) < 20})


if __name__ == "__main__":
    main()
