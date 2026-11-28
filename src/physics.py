"""Physics-structured stochastic NLSE network for seeded modulation instability.

Conventions
-----------
* Units: ps, km, nm, W. Field normalised so that pump peak power = 1 (P0 absorbed in gP0).
* Envelope convention (Agrawal): E = Re[A exp(-i w0 t)], so a spectral component
  exp(-i Om t) sits at optical frequency w0 + Om.  numpy/torch ifft basis is
  exp(+2 pi i f t)  =>  physical offset Om = -2 pi f.
* Propagation variable u = exp(alpha z / 2) A (lossless frame); the loss enters only
  through gamma_eff(z) = gP0 * exp(-alpha z) * (1 + s(z)).
* Each layer k (k = 0..K-1):  u <- Lin_k u (frequency domain) ; u <- N_k u (time domain),
  with N_k evaluated at z_mid = (k + 1/2) dz.  This is Strang splitting up to a
  trailing linear half-step (pure phase -> spectra unchanged) and an extra D(dz/2) on
  the input (negligible).  The true field at z_{k+1} is H_k^{1/2} applied to the
  post-N_k state; that correction is used for the DEL penalty.
* FFTs use norm="ortho" so that sum_t |u|^2 == sum_w |u~|^2.
"""
import math
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from scipy.interpolate import BSpline

C_NM_PS = 299792.458  # speed of light, nm/ps


def bspline_basis(x, n_basis, lo, hi, degree=3):
    """Clamped uniform B-spline design matrix, shape (len(x), n_basis)."""
    n_inner = n_basis - degree + 1
    inner = np.linspace(lo, hi, n_inner)
    t = np.r_[[lo] * degree, inner, [hi] * degree]
    x = np.clip(np.asarray(x, float), lo, hi - 1e-9 * (hi - lo))
    return BSpline.design_matrix(x, t, degree).toarray()


@dataclass
class PhysConfig:
    N: int = 1024
    T: float = 100.0            # ps window
    lam0: float = 1556.8        # nm pump
    L: float = 0.385            # km
    n_layers: int = 154         # dz = 2.5 m
    beta2: float = -1.78        # ps^2/km
    beta3: float = 0.07         # ps^3/km
    gamma: float = 8.4          # /W/km
    loss_db: float = 6.1        # total over L
    gP0_init: float = 39.0      # /km
    gP0_prior_sigma: float = math.log(3.0)   # wide log-normal prior
    pump_fwhm: float = 12.0     # ps (intensity FWHM)
    seed_fwhm: float = 24.0     # ps
    seed_db_init: float = -25.0
    noise_db_init: float = -60.0
    det_fwhm: float = 0.48      # nm
    band_nm: float = 12.0       # MI band half-width for variant B
    n_z_knots: int = 8
    n_noise_knots: int = 12
    n_gain_knots: int = 16
    n_seedlam_knots: int = 6
    pump_jitter_init: float = 0.003  # per-shot pump power jitter (relative std)
    pump_jitter_max: float = 0.05    # physical bound on rms pump power jitter
    n_resp_knots: int = 10          # detector spectral response spline
    det_noise_init: float = 0.01  # per-shot additive detector noise std (normalised data units)
    n_cases_total: int = 60000
    ckpt_segment: int = 11      # layers per gradient-checkpoint segment
    # variant B
    b_switch_frac: float = 1.0 / 3.0
    b_h0: int = 16
    b_h1: int = 82
    b_amp: float = 0.05
    # variant C
    c_taps: int = 16            # FIR half-length of per-layer log-filter correction
    n_traj_shots: int = 16      # shots used for the DEL penalty
    del_band: bool = True       # DEL penalty restricted to the MI band (see del_residual)
    # v2: detector-axis calibration.  Convention: detector pixel labelled lambda samples the
    # simulated (true) wavelength lambda + det_shift.
    det_shift_init: float = 0.0
    shift_trainable: bool = True
    # v2: optical passband edge of the DFT waveshaper (true wavelength, nm), applied to the
    # optical spectrum before the 0.48 nm blur (the pump sits just below this edge)
    edge_filter: bool = False
    edge_lam_init: float = 1557.0
    edge_w_init: float = 0.05
    # v2 controls for the DEL experiment
    c_phase_only: bool = False  # free filters restricted to all-pass (|H| = 1)
    c_l2: float = 0.0           # function-space L2 penalty on the free filters (generic regulariser)
    freeze_gP0: bool = False    # causal test: keep gamma*P0 at its initial value


class MIModel(nn.Module):
    """variant in {'nominal','A','B','C','ABC'}  (ABC = A + B branch + C free filters)"""

    def __init__(self, cfg: PhysConfig, det_lam, variant="A", device="cuda",
                 rdtype=torch.float32):
        super().__init__()
        self.cfg = cfg
        self.variant = variant
        self.rdtype = rdtype
        self.cdtype = torch.complex64 if rdtype == torch.float32 else torch.complex128
        N, T = cfg.N, cfg.T
        dt = T / N
        self.dt = dt
        self.K = cfg.n_layers
        self.dz = cfg.L / cfg.n_layers
        self.alpha = cfg.loss_db / 10.0 * math.log(10.0) / cfg.L  # power loss /km

        t = (np.arange(N) - N // 2) * dt
        f = np.fft.fftfreq(N, d=dt)                # THz
        Om = -2 * np.pi * f                        # rad/ps (physical offset)
        f0 = C_NM_PS / cfg.lam0
        lam = C_NM_PS / (f0 + Om / (2 * np.pi))    # nm per bin
        self.lam_np = lam
        reg = lambda name, arr, dt_=rdtype: self.register_buffer(
            name, torch.as_tensor(np.asarray(arr), dtype=dt_), persistent=False)
        reg("t", t)
        reg("Om", Om)
        reg("lam", lam)
        reg("det_lam", np.asarray(det_lam, float))
        self.Om_ref = 2 * np.pi * 1.5  # rad/ps, edge of MI band (~12 nm)
        Knom = cfg.beta2 / 2 * Om ** 2 + cfg.beta3 / 6 * Om ** 3  # rad/km
        reg("Knom", Knom)
        # frequency basis for dispersion correction (Om/Om_ref)^m, m=2,3,4 scaled to
        # nominal beta2 phase at Om_ref
        scale = abs(cfg.beta2) / 2 * self.Om_ref ** 2
        reg("disp_basis", np.stack([scale * (Om / self.Om_ref) ** m for m in (2, 3, 4)], 0))

        zk = (np.arange(self.K) + 0.5) * self.dz
        self.z_mid_np = zk
        reg("z_mid", zk)
        reg("Bz", bspline_basis(zk, cfg.n_z_knots, 0.0, cfg.L))
        # z at state boundaries (for DEL intervals use z_mid of each layer)
        reg("att", np.exp(-self.alpha * zk))

        # noise shape basis over physical frequency (+-5.12 THz)
        fmax = 1 / (2 * dt)
        reg("Bnoise", bspline_basis(Om / (2 * np.pi), cfg.n_noise_knots, -fmax, fmax))
        # case-index gain drift basis evaluated on demand
        self._gain_lo, self._gain_hi = 0.0, float(cfg.n_cases_total)
        # band for variant B
        band = np.where(np.abs(lam - cfg.lam0) <= cfg.band_nm)[0]
        reg("band_idx", band, torch.long)
        self.nb = len(band)

        # ---- shared calibration parameters (stage 1+) ----
        self.log_gP0 = nn.Parameter(torch.tensor(math.log(cfg.gP0_init)), requires_grad=not cfg.freeze_gP0)
        self.noise_db = nn.Parameter(torch.tensor(float(cfg.noise_db_init)))
        self.noise_shape = nn.Parameter(torch.zeros(cfg.n_noise_knots))
        self.seed_db = nn.Parameter(torch.tensor(float(cfg.seed_db_init)))
        self.log_scale = nn.Parameter(torch.tensor(0.0))
        self.gain_coef = nn.Parameter(torch.zeros(cfg.n_gain_knots))
        self.bg = nn.Parameter(torch.tensor(0.0))                    # detector background (data units)
        self.log_det_noise = nn.Parameter(torch.tensor(math.log(cfg.det_noise_init)))  # per-shot detector noise
        # per-shot pump power jitter, parametrised as softplus-free log std (floor 1e-6)
        r0 = min(max(cfg.pump_jitter_init / cfg.pump_jitter_max, 1e-6), 1 - 1e-6)
        self.log_pjit = nn.Parameter(torch.tensor(math.log(r0 / (1 - r0))))  # logit of pjit/pjit_max
        # detector spectral response (log gain spline over the 82 pixels) + wavelength shift (nm)
        dl = np.asarray(det_lam, float)
        reg("Bresp", bspline_basis(dl, cfg.n_resp_knots, dl.min(), dl.max()))
        self.det_resp = nn.Parameter(torch.zeros(cfg.n_resp_knots))
        self.det_shift = nn.Parameter(torch.tensor(float(cfg.det_shift_init)),
                                      requires_grad=bool(cfg.shift_trainable))
        if cfg.edge_filter:
            self.edge_lam = nn.Parameter(torch.tensor(float(cfg.edge_lam_init)))
            self.log_edge_w = nn.Parameter(torch.tensor(math.log(cfg.edge_w_init)))
        # ---- corrections (stage 3) ----
        self.disp_corr = nn.Parameter(torch.zeros(cfg.n_z_knots, 3))
        self.gamma_corr = nn.Parameter(torch.zeros(cfg.n_z_knots))
        self.log_det_fwhm = nn.Parameter(torch.tensor(math.log(cfg.det_fwhm)))
        self.seed_lam_corr = nn.Parameter(torch.zeros(cfg.n_seedlam_knots))
        self.pdrift_coef = nn.Parameter(torch.zeros(cfg.n_gain_knots))  # pump-power drift vs case index

        # ---- variant B: expanding-cone residual branches ----
        self.branches = nn.ModuleList()
        self.k_switch = self.K
        if variant in ("B", "ABC"):
            self.k_switch = int(round(cfg.b_switch_frac * self.K))
            nlay = self.K - self.k_switch
            for j in range(nlay):
                h = int(round(cfg.b_h0 + (cfg.b_h1 - cfg.b_h0) * j / max(nlay - 1, 1)))
                l1 = nn.Linear(self.nb, h)
                l2 = nn.Linear(h, 2 * self.nb)
                nn.init.zeros_(l2.weight)
                nn.init.zeros_(l2.bias)
                self.branches.append(nn.Sequential(l1, nn.GELU(), l2))

        # ---- variant C: free per-layer log-filters + free per-layer Kerr scale ----
        if variant in ("C", "ABC"):
            M = cfg.c_taps
            n = np.arange(-M, M + 1)
            # basis e^{-2 pi i f n dt}: FIR taps in log-frequency-response domain
            ang = -2 * np.pi * np.outer(n, f) * dt
            self.register_buffer("fir_cos", torch.as_tensor(np.cos(ang), dtype=rdtype), persistent=False)
            self.register_buffer("fir_sin", torch.as_tensor(np.sin(ang), dtype=rdtype), persistent=False)
            self.c_wr = nn.Parameter(torch.zeros(self.K, 2 * M + 1))
            self.c_wi = nn.Parameter(torch.zeros(self.K, 2 * M + 1))
            self.c_rho = nn.Parameter(torch.zeros(self.K))

        self.to(device)

    # ------------------------------------------------------------------ groups
    def param_groups(self):
        calib = ([self.log_gP0] if self.log_gP0.requires_grad else []) + [self.noise_db, self.noise_shape, self.seed_db,
                 self.log_scale, self.gain_coef, self.bg, self.log_det_noise, self.log_pjit,
                 self.det_resp]
        if self.det_shift.requires_grad:
            calib.append(self.det_shift)
        if self.cfg.edge_filter:
            calib += [self.edge_lam, self.log_edge_w]
        corr = [self.disp_corr, self.gamma_corr, self.log_det_fwhm, self.seed_lam_corr, self.pdrift_coef]
        branch = list(self.branches.parameters())
        free = [self.c_wr, self.c_wi, self.c_rho] if self.variant in ("C", "ABC") else []
        return dict(calib=calib, corr=corr, branch=branch, free=free)

    # ------------------------------------------------------------- components
    def pjit(self):
        return self.cfg.pump_jitter_max * torch.sigmoid(self.log_pjit)

    def gP0(self):
        return torch.exp(self.log_gP0)

    def gamma_eff(self):
        """gamma_eff(z_mid) * P0, shape (K,)"""
        s = self.Bz @ self.gamma_corr
        g = self.gP0() * self.att * (1 + s)
        if self.variant in ("C", "ABC"):
            g = g * torch.exp(self.c_rho)
        return g

    def gamma_ref(self):
        """Reference (A-structured) gamma_eff used in the DEL Hamiltonian."""
        return self.gP0() * self.att * (1 + self.Bz @ self.gamma_corr)

    def K_eff(self):
        """Per-layer propagation constant (rad/km), shape (K, N): nominal + A correction."""
        coef = self.Bz @ self.disp_corr                    # (K, 3)
        return self.Knom[None, :] + coef @ self.disp_basis  # (K, N)

    def lin_logH(self):
        """log of per-layer linear transfer function (complex), shape (K, N)."""
        ph = self.K_eff() * self.dz
        if self.variant in ("C", "ABC"):
            cr, ci = self.free_logH()
            if self.cfg.c_phase_only:
                cr = torch.zeros_like(cr)
            return torch.complex(cr, ph + ci)
        return torch.complex(torch.zeros_like(ph), ph)

    def free_logH(self):
        """Free per-layer log-filter (log-gain, phase), each (K, N)."""
        cr = self.c_wr @ self.fir_cos - self.c_wi @ self.fir_sin
        ci = self.c_wr @ self.fir_sin + self.c_wi @ self.fir_cos
        return cr, ci

    def _Bidx(self, idx):
        Bg = bspline_basis(idx.detach().cpu().numpy(), self.cfg.n_gain_knots,
                           self._gain_lo, self._gain_hi)
        return torch.as_tensor(Bg, dtype=self.rdtype, device=self.gain_coef.device)

    def gain(self, idx):
        return torch.exp(self.log_scale + self._Bidx(idx) @ self.gain_coef)

    def pump_drift(self, idx):
        """Per-case multiplicative pump-power (=> gamma P0) drift, shape (B,)."""
        return torch.exp(self._Bidx(idx) @ self.pdrift_coef)

    def seed_level(self, lam_s):
        """Seed power relative to pump peak (linear), per seed wavelength."""
        lo, hi = self.cfg.lam0 - 12.0, self.cfg.lam0 + 12.0
        B = bspline_basis(lam_s.detach().cpu().numpy().ravel(), self.cfg.n_seedlam_knots, lo, hi)
        B = torch.as_tensor(B, dtype=self.rdtype, device=self.seed_db.device)
        db = self.seed_db + (B @ self.seed_lam_corr).view(lam_s.shape)
        return 10 ** (db / 10)

    def noise_psd(self):
        """Per-bin noise power (ortho units), shape (N,)."""
        shape = torch.exp(self.Bnoise @ self.noise_shape)
        return 10 ** (self.noise_db / 10) * shape

    def input_field(self, seeds, xi, zeta=None):
        """seeds (B,4) -> frequency-domain field (B, M, N); xi (M, N) complex std normal;
        zeta (M,) std normal for per-shot pump power jitter."""
        cfg = self.cfg
        t = self.t
        lam_s = seeds[:, :2]
        phi_s = seeds[:, 2:4]
        pump = torch.exp(-2 * math.log(2) * t ** 2 / cfg.pump_fwhm ** 2)
        env_s = torch.exp(-2 * math.log(2) * t ** 2 / cfg.seed_fwhm ** 2)
        f0 = C_NM_PS / cfg.lam0
        Om_s = 2 * math.pi * (C_NM_PS / lam_s - f0)          # (B,2) rad/ps
        amp_s = torch.sqrt(self.seed_level(lam_s))           # (B,2)
        phase = -Om_s[:, :, None] * t[None, None, :] + phi_s[:, :, None]  # (B,2,N)
        seedf = (amp_s[:, :, None] * env_s[None, None, :]) * torch.exp(1j * phase.to(self.rdtype))
        Sf = torch.fft.fft(seedf.sum(1), norm="ortho")        # (B,N)
        Pf = torch.fft.fft(pump.to(self.cdtype), norm="ortho")  # (N,)
        nf = torch.sqrt(self.noise_psd()).to(self.cdtype) * xi  # (M,N)
        if zeta is not None:
            amp = torch.sqrt(torch.clamp(1 + self.pjit() * zeta, min=0.05))  # (M,)
            pump_sh = amp.to(self.cdtype)[:, None] * Pf[None, :]  # (M,N)
        else:
            pump_sh = Pf[None, :]
        return Sf[:, None, :] + (pump_sh + nf)[None, :, :]

    def det_matrix(self):
        w = torch.exp(self.log_det_fwhm)
        d = (self.det_lam[:, None] + self.det_shift) - self.lam[None, :]
        Kd = torch.exp(-4 * math.log(2) * d ** 2 / w ** 2)
        Kd = Kd / Kd.sum(1, keepdim=True)
        if self.cfg.edge_filter:
            # optical long-pass edge on the true wavelength axis, before the blur
            Kd = Kd * torch.sigmoid((self.lam - self.edge_lam) / torch.exp(self.log_edge_w))[None, :]
        return Kd * torch.exp(self.Bresp @ self.det_resp)[:, None]  # (82, N)

    # ------------------------------------------------------------ propagation
    def _branch(self, j, Af):
        Ab = Af.index_select(-1, self.band_idx)
        p = Ab.real ** 2 + Ab.imag ** 2
        x = F.layer_norm(torch.log(p + 1e-8), (self.nb,))
        y = self.branches[j](x)
        a, b = y.chunk(2, -1)
        fac = torch.exp(torch.complex(self.cfg.b_amp * torch.tanh(a), b))
        return Af.index_copy(-1, self.band_idx, Ab * fac)

    def _segment(self, Af, k0, k1, H, g, n_traj):
        traj = []
        dz = self.dz
        for k in range(k0, k1):
            Af = Af * H[k]
            A = torch.fft.ifft(Af, norm="ortho")
            A = A * torch.exp(1j * (g[:, k, None, None] * dz) * (A.real ** 2 + A.imag ** 2))
            Af = torch.fft.fft(A, norm="ortho")
            if k >= self.k_switch and len(self.branches):
                Af = self._branch(k - self.k_switch, Af)
            if n_traj:
                traj.append(Af[:, :n_traj])
        if n_traj:
            return Af, torch.stack(traj, 0)
        return Af, Af.new_zeros(())

    def propagate(self, Af, n_traj=0, use_ckpt=True, pd=None):
        logH = self.lin_logH()
        H = torch.exp(logH)
        g = self.gamma_eff()[None, :]
        if pd is not None:
            g = g * pd[:, None]
        else:
            g = g.expand(Af.shape[0], -1)
        seg = self.cfg.ckpt_segment
        trajs = []
        for k0 in range(0, self.K, seg):
            k1 = min(k0 + seg, self.K)
            if use_ckpt and torch.is_grad_enabled():
                Af, tr = checkpoint(self._segment, Af, k0, k1, H, g, n_traj, use_reentrant=False)
            else:
                Af, tr = self._segment(Af, k0, k1, H, g, n_traj)
            if n_traj:
                trajs.append(tr)
        traj = None
        if n_traj:
            traj = torch.cat(trajs, 0)  # (K, B, S, N) post-N states
            # shift to true positions z_{k+1}: apply half linear step of layer k
            Hh = torch.exp(0.5 * logH)
            traj = traj * Hh[:, None, None, :]
        return Af, traj, logH

    def detect(self, Af):
        P = Af.real ** 2 + Af.imag ** 2                  # (B,M,N)
        return P @ self.det_matrix().T                   # (B,M,82)

    def forward(self, seeds, idx, xi, n_traj=0, use_ckpt=True):
        """xi: (M, N) or (M, N+P) complex noise bank; the extra P columns (real part) give
        the per-shot additive detector noise."""
        N = self.cfg.N
        P = self.det_lam.shape[0]
        pd = self.pump_drift(idx)
        zeta = xi[:, N].imag * math.sqrt(2.0) if xi.shape[1] > N else None
        A0 = self.input_field(seeds, xi[:, :N], zeta)
        Af, traj, logH = self.propagate(A0, n_traj=n_traj, use_ckpt=use_ckpt, pd=pd)
        S = self.detect(Af)                                               # (B,M,P)
        S = S * (self.gain(idx) * math.exp(-self.alpha * self.cfg.L))[:, None, None]
        if xi.shape[1] >= N + P:
            eta = xi[:, N:N + P].real * math.sqrt(2.0)                    # (M,P) std normal
            S = S + torch.exp(self.log_det_noise) * eta[None]
        mean, rmap = shot_stats(S)
        mean = mean + self.bg
        out = dict(spec=mean, map=rmap, pd=pd)
        if n_traj:
            # our layer sequence = Strang applied to H_0^{1/2} A0, so u_0 = H_0^{1/2} A0
            U0 = A0[:, :n_traj] * torch.exp(0.5 * logH[0])
            U = torch.cat([U0[None], traj], 0)  # (K+1, B, S, N)
            out["U"] = U
        return out

    # --------------------------------------------------------------- penalties
    def correction_penalty(self):
        cfg = self.cfg
        p = {}
        p["gP0_prior"] = ((self.log_gP0 - math.log(cfg.gP0_init)) / cfg.gP0_prior_sigma) ** 2 * 1e-3
        p["disp"] = 1e-2 * (self.disp_corr ** 2).mean()
        p["gamma"] = 1e-2 * (self.gamma_corr ** 2).mean()
        p["det"] = 1e-2 * (self.log_det_fwhm - math.log(cfg.det_fwhm)) ** 2
        p["seedlam"] = 1e-4 * (self.seed_lam_corr ** 2).mean()
        d2 = self.gain_coef[2:] - 2 * self.gain_coef[1:-1] + self.gain_coef[:-2]
        p["gain"] = 1e-2 * (d2 ** 2).mean() + 1e-2 * self.gain_coef.mean() ** 2
        r2 = self.det_resp[2:] - 2 * self.det_resp[1:-1] + self.det_resp[:-2]
        p["resp"] = 1e-2 * (r2 ** 2).mean() + 1e-2 * self.det_resp.mean() ** 2
        if self.det_shift.requires_grad:
            p["shift"] = 1e-3 * (self.det_shift - cfg.det_shift_init) ** 2
        if cfg.edge_filter:
            p["edge"] = 1e-2 * (self.edge_lam - cfg.edge_lam_init) ** 2
        n2 = self.noise_shape[2:] - 2 * self.noise_shape[1:-1] + self.noise_shape[:-2]
        p["noise"] = 1e-3 * (n2 ** 2).mean() + 1e-4 * self.noise_shape.mean() ** 2
        d2p = self.pdrift_coef[2:] - 2 * self.pdrift_coef[1:-1] + self.pdrift_coef[:-2]
        p["pdrift"] = (1e-2 * (d2p ** 2).mean() + 1e-2 * self.pdrift_coef.mean() ** 2
                       + 1e-3 * (self.pdrift_coef ** 2).mean())
        if self.variant in ("C", "ABC"):
            p["free"] = 1e-2 * ((self.c_wr ** 2).mean() + (self.c_wi ** 2).mean()) + 1e-2 * (self.c_rho ** 2).mean()
            if cfg.c_l2 > 0:
                # generic function-space regulariser (control for the DEL penalty): in-band
                # mean |log H_free|^2 + Kerr-scale deviation
                cr, ci = self.free_logH()
                if cfg.c_phase_only:
                    cr = torch.zeros_like(cr)
                cr = cr.index_select(-1, self.band_idx); ci = ci.index_select(-1, self.band_idx)
                p["free_l2"] = cfg.c_l2 * ((cr ** 2 + ci ** 2).mean() + (self.c_rho ** 2).mean())
        return p

    def del_residual(self, U, pd=None):
        """Discrete Euler-Lagrange residual of the midpoint discrete Lagrangian.

        U: (K+1, B, S, N) frequency-domain (ortho) states u_k at z_k = k dz, lossless frame.
        L_d(a,b) = dz*[(i/2)(<m,(b-a)/dz> - c.c.) - H(m)],  m = (a+b)/2
                 = -Im<a,b> - dz*H(m)
        H(m) = -sum_w K(w,z)|m~|^2 - (gamma_eff(z)/2) sum_t |m|^4   (NLSE Hamiltonian)
        DEL_k = dL/du_k^* [L_d(u_{k-1},u_k) + L_d(u_k,u_{k+1})] via autograd.
        Returns relative mean |DEL|^2 (normalised by |i du/dz|^2 scale).
        """
        dz = self.dz
        a, b = U[:-1], U[1:]
        m = 0.5 * (a + b)
        kin = -(torch.conj(a) * b).imag.sum(-1)                 # (K,B,S)
        Kz = self.K_eff()                                       # (K,N)
        Hlin = -(Kz[:, None, None, :] * (m.real ** 2 + m.imag ** 2)).sum(-1)
        mt = torch.fft.ifft(m, norm="ortho")
        g = self.gamma_ref()[:, None] * (pd[None, :] if pd is not None else 1.0)   # (K,B)
        Hnl = -0.5 * g[:, :, None] * ((mt.real ** 2 + mt.imag ** 2) ** 2).sum(-1)
        Ld = kin - dz * (Hlin + Hnl)
        grad = torch.autograd.grad(Ld.sum(), U, create_graph=True)[0]  # = 2 dL/dU*
        DEL = 0.5 * grad[1:-1] / dz
        dU = U[2:] - U[:-2]
        if self.cfg.del_band:
            # restrict to the MI band (+-band_nm): ~98% of the full-band residual of an exact
            # split-step trajectory sits in noise-only bins where K*dz ~ 2 rad (leapfrog error)
            DEL = DEL.index_select(-1, self.band_idx)
            dU = dU.index_select(-1, self.band_idx)
        scale = (dU.abs() ** 2).mean().detach() / (2 * dz) ** 2
        return (DEL.abs() ** 2).mean() / (scale + 1e-30), DEL

    def del_residual_analytic(self, U, pd=None):
        """Closed-form version of the same residual (for verification)."""
        dz = self.dz
        a, b = U[:-1], U[1:]
        m = 0.5 * (a + b)
        Kz = self.K_eff()
        mt = torch.fft.ifft(m, norm="ortho")
        g = self.gamma_ref()[:, None] * (pd[None, :] if pd is not None else 1.0)   # (K,B)
        G = -Kz[:, None, None, :] * m - g[:, :, None, None] * torch.fft.fft(
            (mt.real ** 2 + mt.imag ** 2) * mt, norm="ortho")
        DEL = 1j * (U[2:] - U[:-2]) / (2 * dz) - 0.5 * (G[:-1] + G[1:])
        return DEL

    def summary(self):
        with torch.no_grad():
            d = dict(gP0=float(self.gP0()), noise_db=float(self.noise_db),
                     seed_db=float(self.seed_db), det_fwhm=float(torch.exp(self.log_det_fwhm)),
                     log_scale=float(self.log_scale),
                     gamma_corr=self.gamma_corr.tolist(),
                     disp_corr=self.disp_corr.tolist(),
                     noise_shape=self.noise_shape.tolist(),
                     gain_coef=self.gain_coef.tolist(), bg=float(self.bg),
                     det_noise=float(torch.exp(self.log_det_noise)),
                     pump_jitter=float(self.pjit()),
                     det_resp=self.det_resp.tolist(), det_shift=float(self.det_shift),
                     pdrift_coef=self.pdrift_coef.tolist(),
                     seed_lam_corr=self.seed_lam_corr.tolist())
            if self.cfg.edge_filter:
                d["edge_lam"] = float(self.edge_lam)
                d["edge_w"] = float(torch.exp(self.log_edge_w))
            if self.variant in ("C", "ABC"):
                cr, ci = self.free_logH()
                if self.cfg.c_phase_only:
                    cr = torch.zeros_like(cr)
                d["free_net_gain_db_max"] = float(10 / math.log(10) * 2 * cr.sum(0).max())
                d["free_net_gain_db_min"] = float(10 / math.log(10) * 2 * cr.sum(0).min())
                d["c_rho"] = self.c_rho.tolist()
                d["c_w_rms"] = float(torch.sqrt((self.c_wr ** 2 + self.c_wi ** 2).mean()))
        return d


def shot_stats(S, eps=1e-20):
    """S: (B, M, P) per-shot detector spectra -> mean (B,P) and Pearson map in [0,1] (B,P,P).
    Covariances accumulated in float64."""
    S64 = S.double()
    M = S64.shape[1]
    mean = S64.mean(1)
    X = S64 - mean[:, None, :]
    cov = X.transpose(1, 2) @ X / (M - 1)
    var = torch.diagonal(cov, dim1=1, dim2=2)
    sd = torch.sqrt(var.clamp_min(eps * (mean ** 2).amax(1, keepdim=True) + 1e-300))
    r = cov / (sd[:, :, None] * sd[:, None, :])
    return mean.to(S.dtype), ((r + 1) / 2).to(S.dtype)


def pearson01(S):
    return shot_stats(S)[1]
