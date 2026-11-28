"""v7 shared code: BASE loader with adjustable input conditions, line noise and case latents;
seed-structure metrics; phase-flip groups.

BASE = v6 pooled-shots physics network, seed 0 (results_v6 P_s0, best-on-val state).
Input condition (dict, all 0 / 1 = nominal):
  phi_off    global seed-pump phase offset added to both seed phases (rad)
  phi_sign   +1 / -1: sign of the seed phases
  tau        seed-pump delay (ps); a true delay: envelope and carrier both shift
  dur        seed duration factor (constant seed energy)
  chirp      seed linear chirp C from a quadratic spectral phase: duration x sqrt(1 + C^2), same spectrum
  dlam_pump  pump wavelength offset (nm); the pump moves on the grid, the detector axis does not
  dlam_seed  common seed wavelength offset (nm); the seed-level calibration stays at the labelled value
Seed-structure metrics (maps in (r+1)/2 units, off-diagonal |i-j| > 4):
  case_std     sqrt(mean over pixels of the variance across cases)            [fair data target 0.075]
  phase_sens   RMS map change between phi2 and phi2 + pi (8-value sweep, 10 val cases, independent
               noise per value), minus in quadrature the change between two noise draws of the same
               input                                                           [data 0.072]
  flip         idler phase-flip fit: rho(dphi) = a + b cos(dphi - c) at the idler-pair pixel of groups of
               training-pool cases with both seeds within 0.1 nm; amplitude ratio b_model / b_data and
               phase shift c_model - c_data.
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v6_common as C6
import train_v5 as T
import train_v6 as T6
from v5_common import DEV, ROOT, offdiag_mask
from physics import C_NM_PS

V7 = os.path.join(ROOT, "results_v7"); CK7 = os.path.join(V7, "checkpoints")
for _d in (V7, CK7, os.path.join(V7, "runs"), os.path.join(V7, "queue"), os.path.join(V7, "logs")):
    os.makedirs(_d, exist_ok=True)
BASE_RUN = "P_s0"
NOMINAL = dict(phi_off=0.0, phi_sign=1.0, tau=0.0, dur=1.0, chirp=0.0, dlam_pump=0.0, dlam_seed=0.0)
PRIOR_SD = [0.05, 2.0, 3.0, math.pi / 4]            # pump power (fraction), seed power (dB), noise (dB), seed-pump phase (rad)
OFF = offdiag_mask()
COND_FILE = os.path.join(V7, "input_condition.json")


class MRModelV7(T6.MRModelV6):
    """Pooled-shots network + input condition + optional line noise (E) + optional case latents (F)."""

    def setup_v7(self, cond=None, line=False, latent=False):
        self.icond = dict(NOMINAL, **(cond or {}))
        self.line_on, self.latent_on = line, latent
        self._line, self._z = None, None
        dev = self.base.t.device
        if line:
            lg = lambda p: math.log(p / (1 - p))
            self.line_a = nn.Parameter(torch.full((2,), lg(0.01 / 0.10), device=dev))     # [pump, seeds] amplitude, cap 10%
            self.line_p = nn.Parameter(torch.full((2,), lg(0.01 / 0.50), device=dev))     # phase, cap 0.5 rad
        if latent:
            enc = nn.Sequential(nn.Linear(82, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 8))
            nn.init.zeros_(enc[-1].weight); nn.init.zeros_(enc[-1].bias)
            self.encoder = enc.to(dev)
            self.register_buffer("prior_sd", torch.tensor(PRIOR_SD, device=dev), persistent=False)
        base = self.base
        self._pd_orig = base.pump_drift
        base.pump_drift = self._pump_drift
        base.input_field = self._input_field

    def line_sigmas(self):
        return 0.10 * torch.sigmoid(self.line_a), 0.50 * torch.sigmoid(self.line_p)

    def _pump_drift(self, idx):
        pd = self._pd_orig(idx)
        if getattr(self, "fine_p", None) is not None:                   # v9: finer pump-power drift
            pd = pd * torch.exp(self._bfine(idx) @ self.fine_p)
        if self._z is not None:
            pd = pd * (1 + self._z[:, 0])
        return pd

    def _input_field(self, seeds, xi, zeta=None):
        base, c = self.base, self.icond
        cfg, t = base.cfg, base.t
        z = self._z
        S = xi.shape[0]
        line = self._line if (self._line is not None and self._line.shape[0] == S) else None
        lam_lab = seeds[:, :2]
        phi = c["phi_sign"] * seeds[:, 2:4] + c["phi_off"]
        if z is not None:
            phi = phi + z[:, 3:4]
        f0 = C_NM_PS / cfg.lam0
        Om_s = 2 * math.pi * (C_NM_PS / (lam_lab + c["dlam_seed"]) - f0)                 # (B,2)
        if c.get("ph_lin", 0.0) or c.get("ph_quad", 0.0):                                # v8: wavelength-dependent seed phase
            Om_lab = 2 * math.pi * (C_NM_PS / lam_lab - f0)                              # rad/ps, labelled wavelengths
            phi = phi + c.get("ph_lin", 0.0) * Om_lab + 0.5 * c.get("ph_quad", 0.0) * Om_lab ** 2
        if getattr(self, "phase_fn", None) is not None:                                  # v8: learnable per-seed phase delta(lambda)
            phi = phi + self.phase_fn(lam_lab)
        amp_s = torch.sqrt(base.seed_level(lam_lab))
        if z is not None:
            amp_s = amp_s * 10 ** (z[:, 1:2] / 20)
        stretch = c["dur"] * math.sqrt(1 + c["chirp"] ** 2)
        a1 = 2 * math.log(2) / (cfg.seed_fwhm * stretch) ** 2
        tt = t - c["tau"]
        env = torch.exp(-a1 * tt ** 2) / math.sqrt(stretch)
        if c.get("shape") == "sinc":                                   # v9: flat-top filtered seeds (37 GHz), 10 GHz filter edge
            env = torch.sinc(0.037 * tt / c["dur"]) * torch.exp(-tt ** 2 / (2 * 37.5 ** 2))
        ph = -Om_s[:, :, None] * tt[None, None, :] + phi[:, :, None] + c["chirp"] * a1 * (tt ** 2)[None, None, :]
        seedf = (amp_s[:, :, None] * env[None, None, :]) * torch.exp(1j * ph.to(base.rdtype))   # (B,2,N)
        pump = torch.exp(-2 * math.log(2) * t ** 2 / cfg.pump_fwhm ** 2).to(base.cdtype)
        if c.get("shape") == "sinc":                                   # v9: 74 GHz flat-top pump
            pump = (torch.sinc(0.074 * t) * torch.exp(-t ** 2 / (2 * 37.5 ** 2))).to(base.cdtype)
        if c["dlam_pump"] != 0.0:
            Om_p = 2 * math.pi * (C_NM_PS / (cfg.lam0 + c["dlam_pump"]) - f0)
            pump = pump * torch.exp(-1j * Om_p * t)
        Pf = torch.fft.fft(pump, norm="ortho")
        if line is not None:
            sa, sp = self.line_sigmas()
            fs = (1 + sa[1] * line[:, 2:4]) * torch.exp(1j * sp[1] * line[:, 4:6])       # (S,2)
            Sf = torch.fft.fft((seedf[:, None, :, :] * fs[None, :, :, None]).sum(2), norm="ortho")   # (B,S,N)
        else:
            Sf = torch.fft.fft(seedf.sum(1), norm="ortho")[:, None, :]
        if zeta is not None:
            amp = torch.sqrt(torch.clamp(1 + base.pjit() * zeta, min=0.05)).to(base.cdtype)
        else:
            amp = torch.ones(S, dtype=base.cdtype, device=t.device)
        if line is not None:
            amp = amp * (1 + sa[0] * line[:, 0]) * torch.exp(1j * sp[0] * line[:, 1])
        pump_sh = amp[:, None] * Pf[None, :]                                             # (S,N)
        nf = torch.sqrt(base.noise_psd()).to(base.cdtype) * xi                           # (S,N)
        if getattr(self, "ase1", False):                                # v9: ASE only in 1544.5-1557.5 nm, 20 dB lower elsewhere
            nf = nf * torch.where((base.lam >= 1544.5) & (base.lam <= 1557.5), 1.0, 0.1).to(nf.real.dtype)[None, :]
        if z is not None:
            nf = nf[None] * (10 ** (z[:, 2] / 20))[:, None, None]
            return Sf + pump_sh[None] + nf
        return Sf + (pump_sh + nf)[None]

    # ---- v8: time-stretch (DFT) trace jitter: each shot's detected spectrum is shifted sideways
    def jitter_sigmas(self):
        """(uniform shift, stretch about the pump) standard deviations in pixels; stretch = shift at the far end."""
        if getattr(self, "jit_fixed", None) is not None:
            return self.jit_fixed
        if getattr(self, "jit_log", None) is not None:
            return torch.exp(self.jit_log[0]), torch.exp(self.jit_log[1])
        return None

    def _bfine(self, idx):
        from physics import bspline_basis
        return torch.as_tensor(bspline_basis(idx.detach().cpu().numpy(), self.fine_p.shape[0], 0.0, 60000.0), dtype=self.fine_p.dtype, device=self.fine_p.device)

    def v9_penalty(self):
        p = 0.0
        for nm in ("fine_p", "fine_g"):
            q = getattr(self, nm, None)
            if q is not None:
                p = p + 1e-2 * ((q[2:] - 2 * q[1:-1] + q[:-2]) ** 2).mean() + 1e-3 * (q ** 2).mean()
        if getattr(self, "det_k", None) is not None:
            p = p + 1e-3 * (self.det_k ** 2).sum()
        return p

    def _detect(self, Af, idx, xi):
        js = self.jitter_sigmas()
        if js is None:
            return super()._detect(Af, idx, xi)
        base, N = self.base, self.cfg.N
        P = base.det_lam.shape[0]
        sc = base.gain(idx) * math.exp(-base.alpha * self.cfg.L)
        if getattr(self, "fine_g", None) is not None:                 # v9: finer detector-gain drift
            sc = sc * torch.exp(self._bfine(idx) @ self.fine_g).to(sc.dtype)
        S = base.detect(Af) * sc[:, None, None]                                                        # (B, M, P) optical part
        e1 = (xi[:, N + 1].imag * math.sqrt(2.0)).to(S.dtype); e2 = (xi[:, N + 2].imag * math.sqrt(2.0)).to(S.dtype)
        pos = torch.arange(P, device=S.device, dtype=S.dtype)
        far = (P - 1 - pos) / (P - 1)                              # pixel P-1 is next to the pump, pixel 0 the far end
        d = js[0] * e1[:, None] + js[1] * e2[:, None] * far[None]
        if getattr(self, "jit_u", None) is not None:                  # v9: uniform component (sampling-clock offset), full width exp(jit_u) px
            u = 0.5 * torch.erf((xi[:, N + 3].imag * math.sqrt(2.0)).to(S.dtype) / math.sqrt(2.0))
            d = d + torch.exp(self.jit_u) * u[:, None]
        x = (pos[None] + d).clamp(0, P - 1)                                                            # (M, P)
        i0 = x.detach().floor().clamp(max=P - 2).long(); f = x - i0
        g0 = i0[None].expand(S.shape[0], -1, -1)
        S = torch.gather(S, 2, g0) * (1 - f)[None] + torch.gather(S, 2, g0 + 1) * f[None]
        if getattr(self, "det_k", None) is not None:                  # v9: learned electrical response (9 taps, starts as identity)
            k = self.det_k.clone(); k[4] = k[4] + 1.0; k = (k / k.sum()).to(S.dtype)
            Sp = torch.nn.functional.pad(S.reshape(-1, 1, P), (4, 4), mode="replicate")
            S = torch.nn.functional.conv1d(Sp, k.view(1, 1, 9)).view(S.shape)
        return S + torch.exp(base.log_det_noise) * (xi[:, N:N + P].real * math.sqrt(2.0))[None]

    def draw_bank(self, S, gen):
        bank = super().draw_bank(S, gen)
        if self.line_on:
            bank["line"] = torch.randn(S, 6, generator=gen).to(DEV)
        return bank

    def encode(self, spec_meas, sample):
        mu, lv = self.encoder(spec_meas).chunk(2, -1)
        lv = lv.clamp(-8, 3)
        zs = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if sample else mu
        if getattr(self, "z_clip", None):
            zs = zs.clamp(-self.z_clip, self.z_clip)
        kl = 0.5 * (mu ** 2 + torch.exp(lv) - lv - 1).sum(-1).mean()
        return zs * self.prior_sd, kl, zs

    def forward(self, seeds, idx, bank, z=None, **kw):
        self._line = bank.get("line") if self.line_on else None
        self._z = z if self.latent_on else None
        try:
            return super().forward(seeds, idx, bank, **kw)
        finally:
            self._line, self._z = None, None


def freeze_branch(model):
    for ps in model.psets:
        for n in ("bW1", "bb1", "bW2", "bb2"):
            getattr(ps, n).requires_grad_(False)


def load_cond():
    if os.path.exists(COND_FILE):
        return json.load(open(COND_FILE, encoding="utf-8"))["cond"]
    return dict(NOMINAL)


def build_v7(D, cond=None, line=False, latent=False, jit_cap=None, state=None, state_cap=0.05):
    """BASE architecture as MRModelV7; loads BASE weights unless `state` (a v7 state dict) is given.
    jit_cap: pump-jitter cap of this model; state_cap: the cap under which `state` was saved (the
    jitter value is kept, up to 0.9 x the new cap)."""
    model = T6.build_from_args(dict(arm="pool"), D)
    model.__class__ = MRModelV7
    model.setup_v7(cond, line, latent)
    if state is None:
        rd, ck = C6.run_dirs(BASE_RUN)
        state = torch.load(os.path.join(ck, f"{BASE_RUN}_best.pt"), map_location=DEV, weights_only=False)["model"]
    model.load_state_dict(state, strict=False)
    if jit_cap is not None:
        with torch.no_grad():
            old = state_cap * float(torch.sigmoid(model.base.log_pjit))
            model.base.cfg.pump_jitter_max = jit_cap
            r = min(max(old / jit_cap, 1e-4), 0.9)
            model.base.log_pjit.fill_(math.log(r / (1 - r)))
    freeze_branch(model)
    return model


# ------------------------------------------------------------------------------ predictions
@torch.no_grad()
def predict(model, seeds, idx, shots, seed, B=8, z=None):
    bank = model.draw_bank(shots, torch.Generator().manual_seed(seed))
    S, M = [], []
    for i in range(0, seeds.shape[0], B):
        o = model(seeds[i:i + B], idx[i:i + B], bank, z=None if z is None else z[i:i + B], use_ckpt=False)
        S.append(o["spec"].float().cpu()); M.append(o["map"].float().cpu())
    return torch.cat(S).numpy(), torch.cat(M).numpy()


@torch.no_grad()
def predict_prior(model, seeds, idx, shots_total, seed, n_draw=8, B=8):
    """Seeds-only mode of the latent model: average spectrum and map over n_draw prior draws of z."""
    g = torch.Generator().manual_seed(seed + 77)
    sp, mp = 0, 0
    for k in range(n_draw):
        z = (torch.randn(seeds.shape[0], 4, generator=g) * torch.tensor(PRIOR_SD)).to(DEV)
        s, m = predict(model, seeds, idx, shots_total // n_draw, seed + k, B, z)
        sp, mp = sp + s / n_draw, mp + m / n_draw
    return sp, mp


@torch.no_grad()
def predict_enc(model, seeds, idx, spec_meas, shots, seed, B=8):
    z, _, zs = model.encode(spec_meas, sample=False)
    s, m = predict(model, seeds, idx, shots, seed, B, z)
    return s, m, zs.cpu().numpy()


# ------------------------------------------------------------------------- seed-structure metrics
def case_std(maps):
    m = np.asarray(maps, dtype=np.float64)[:, OFF]
    return float(np.sqrt(m.var(0, ddof=1).mean()))


def phase_sens(pred_fn, va, n_cases=10, shots=1024):
    """pred_fn(seeds, idx, shots, noise_seed) -> (spec, map).  Returns dict(raw, floor, sens)."""
    sd0, ix = va["seeds"][:n_cases], va["idx"][:n_cases]
    maps = []
    for k in range(8):
        sd = sd0.clone(); sd[:, 3] = sd[:, 3] + k * math.pi / 4
        maps.append(pred_fn(sd, ix, shots, 2024 + k)[1][:, OFF])
    raw = float(np.sqrt(np.mean([(maps[k] - maps[k + 4]) ** 2 for k in range(4)])))
    again = pred_fn(sd0, ix, shots, 3000)[1][:, OFF]
    floor = float(np.sqrt(np.mean((maps[0] - again) ** 2)))
    return dict(raw=raw, floor=floor, sens=float(math.sqrt(max(raw ** 2 - floor ** 2, 0.0))))


def idler_pixels(D, lam_seed, lam_pump=1556.8):
    """True idler wavelength 1/l_i = 2/l_p - 1/l_s -> nearest detector pixel (axis corrected by +0.8 nm)."""
    wl = np.asarray(D.ds.corr_wl, dtype=np.float64) + 0.8
    li = 1.0 / (2.0 / lam_pump - 1.0 / np.asarray(lam_seed, dtype=np.float64))
    return np.abs(wl[None, :] - np.atleast_1d(li)[:, None]).argmin(1), li


def build_groups(D, n_groups=30, n_min=30, n_max=40, tol=0.1, min_sep=1.0, seed=7):
    """Groups of non-band training-pool cases with both seeds within `tol` nm of an anchor."""
    pool = D.pool
    pidx = pool["idx"]
    nb = ~D.is_band[pidx]
    sd = pool["seeds"][nb]; rows = np.nonzero(nb)[0]
    rng = np.random.default_rng(seed)
    used = np.zeros(len(sd), bool)
    groups = []
    for a in rng.permutation(len(sd)):
        if len(groups) >= n_groups:
            break
        if used[a] or abs(sd[a, 0] - sd[a, 1]) < min_sep:
            continue
        near = np.nonzero((np.abs(sd[:, 0] - sd[a, 0]) < tol) & (np.abs(sd[:, 1] - sd[a, 1]) < tol) & ~used)[0]
        if len(near) < n_min:
            continue
        near = near[:n_max]
        used[near] = True
        px, li = idler_pixels(D, sd[a, :2])
        if abs(int(px[0]) - int(px[1])) <= 4:
            continue
        r = np.asarray(pool["r"][np.sort(rows[near])], dtype=np.float32)
        order = np.argsort(rows[near])
        groups.append(dict(idx=pidx[rows[near]][order], seeds=sd[near][order], r=r, anchor=sd[a, :2].tolist(), pix=[int(px[0]), int(px[1])], idler_nm=li.tolist()))
    return groups


def cos_fit(x, R):
    """Least squares R(n, ...) = a + b cos(x - c).  Returns a, b, c arrays and the fitted values' R^2."""
    X = np.stack([np.ones_like(x), np.cos(x), np.sin(x)], 1)
    Rf = R.reshape(len(x), -1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(X, Rf, rcond=None)
    res = Rf - X @ coef
    r2 = 1 - (res ** 2).sum(0) / np.maximum(((Rf - Rf.mean(0)) ** 2).sum(0), 1e-30)
    sh = R.shape[1:]
    return coef[0].reshape(sh), np.hypot(coef[1], coef[2]).reshape(sh), np.arctan2(coef[2], coef[1]).reshape(sh), r2.reshape(sh)


def flip_fit(groups, model_r=None):
    """Per group: fit at the idler-pair pixel vs dphi = phi2 - phi1 (and vs phi1 + phi2), data and model."""
    out = []
    for gi, g in enumerate(groups):
        i, j = g["pix"]
        rec = dict(pix=g["pix"], n=len(g["idx"]))
        for nm, x in (("d", g["seeds"][:, 3] - g["seeds"][:, 2]), ("s", g["seeds"][:, 3] + g["seeds"][:, 2])):
            for src, R in (("data", g["r"]),) + ((("model", model_r[gi]),) if model_r is not None else ()):
                a, b, c, r2 = cos_fit(x, R)
                rec[f"{src}_{nm}"] = dict(a=float(a[i, j]), b=float(b[i, j]), c=float(c[i, j]), r2=float(r2[i, j]))
                if nm == "d":
                    bm = b * OFF
                    k = np.unravel_index(np.argmax(bm), bm.shape)
                    rec[f"{src}_peak"] = [int(k[0]), int(k[1])]
                    rec[f"{src}_peak_dist"] = float(min(math.hypot(k[0] - i, k[1] - j), math.hypot(k[0] - j, k[1] - i)))
                    rec[f"{src}_peak_b"] = float(bm.max())
        out.append(rec)
    return out


def flip_summary(fits):
    """Amplitude ratio and circular-mean phase shift (model vs data) over groups, for dphi and sum fits."""
    s = {}
    for nm in ("d", "s"):
        if "model_" + nm not in fits[0]:
            continue
        bd = np.array([f[f"data_{nm}"]["b"] for f in fits]); bm = np.array([f[f"model_{nm}"]["b"] for f in fits])
        dc = np.array([f[f"model_{nm}"]["c"] - f[f"data_{nm}"]["c"] for f in fits])
        w = bd * bm
        v = (w * np.exp(1j * dc)).sum() / max(w.sum(), 1e-30)
        s[nm] = dict(b_data=float(np.median(bd)), b_model=float(np.median(bm)), ratio=float(np.median(bm) / max(np.median(bd), 1e-12)),
                     shift=float(np.angle(v)), concentration=float(abs(v)), r2_data=float(np.median([f[f"data_{nm}"]["r2"] for f in fits])),
                     r2_model=float(np.median([f[f"model_{nm}"]["r2"] for f in fits])))
    if "model_peak_dist" in fits[0]:
        s["model_peak_dist_px"] = float(np.median([f["model_peak_dist"] for f in fits]))
    s["data_peak_dist_px"] = float(np.median([f["data_peak_dist"] for f in fits]))
    return s


def model_groups(pred_fn, groups, shots, n_g=None, n_m=None):
    """Model correlation r = 2m - 1 for the cases of (a subset of) the groups."""
    gs = groups if n_g is None else groups[:n_g]
    out = []
    for g in gs:
        n = len(g["idx"]) if n_m is None else min(n_m, len(g["idx"]))
        sd = torch.tensor(g["seeds"][:n], dtype=torch.float32, device=DEV); ix = torch.tensor(g["idx"][:n], dtype=torch.float32, device=DEV)
        out.append(2 * pred_fn(sd, ix, shots, 2024)[1] - 1)
    return out


def sub_groups(groups, n_g, n_m):
    return [dict(g, idx=g["idx"][:n_m], seeds=g["seeds"][:n_m], r=g["r"][:n_m]) for g in groups[:n_g]]


def structure_metrics(pred_fn, va, groups, mean, shots=1024, n_val=None, n_g=6, n_m=24, with_flip=True):
    """All metrics for one model / setting.  mean = D.train_mean('train')."""
    n = va["seeds"].shape[0] if n_val is None else n_val
    ps, pm = pred_fn(va["seeds"][:n], va["idx"][:n], shots, 2024)
    met = C.summarize(C.per_case(ps, pm, va["spec"][:n].cpu().numpy(), va["map"][:n].cpu().numpy(), mean["spec"], mean["map"]))
    met["case_std"] = case_std(pm)
    met["case_std_data"] = case_std(va["map"][:n].cpu().numpy())
    met.update({"phase_" + k: v for k, v in phase_sens(pred_fn, va, shots=shots).items()})
    if with_flip:
        sg = sub_groups(groups, n_g, n_m)
        fs = flip_summary(flip_fit(sg, model_groups(pred_fn, sg, shots)))
        met["flip_ratio"], met["flip_shift"], met["flip_conc"] = fs["d"]["ratio"], fs["d"]["shift"], fs["d"]["concentration"]
        met["flip_ratio_sum"], met["flip_shift_sum"] = fs["s"]["ratio"], fs["s"]["shift"]
        met["flip_peak_dist_px"] = fs.get("model_peak_dist_px")
    return met, (ps, pm)
