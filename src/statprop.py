"""v3: deterministic statistics propagation for the ABC split-step network.

Two ways to get the mean spectrum and the 82x82 Pearson map without random shots:

* LNA (linear noise approximation): propagate the noise-free mean field A and R real tangent
  columns W through every layer (hand-written JVP of the layer map, incl. the learned branch),
  then use Gaussian intensity statistics at the detector.
* Sigma-point cone: LNA up to layer k*, keep the top-r directions of the covariance factor,
  build 2r+1 sigma points and push them through the remaining layers with the full nonlinear
  network; weighted mean / covariance of the detected spectra ("ut"), or secant columns +
  Gaussian closure ("gauss", my addition).

All functions take the existing MIModel `m` (variant ABC); nothing in physics.py is changed.
"""
import math
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

SQ2PI = math.sqrt(2 * math.pi)


class Basis:
    """Fixed (non-learned) index sets, chosen once from the initial parameters."""

    def __init__(self, m, gP0_ref, n_bins=128, det_margin_nm=1.0):
        cfg = m.cfg
        with torch.no_grad():
            Om = m.Om[m.band_idx].double()
            S = m.noise_psd()[m.band_idx].double()
            Leff = (1 - math.exp(-m.alpha * cfg.L)) / m.alpha
            Oc2 = 4 * gP0_ref / abs(cfg.beta2)
            g = 0.5 * abs(cfg.beta2) * Om.abs() * torch.sqrt(torch.clamp(Oc2 - Om ** 2, min=0))
            score = torch.log(S) + 2 * g * Leff
            top = torch.argsort(score, descending=True)[:n_bins]
            self.bins = m.band_idx[torch.sort(top).values]                    # (n_bins,) grid indices
            lam_lo = float(m.det_lam.min() + m.det_shift) - det_margin_nm
            lam_hi = float(m.det_lam.max() + m.det_shift) + det_margin_nm
            self.dbins = torch.nonzero((m.lam >= lam_lo) & (m.lam <= lam_hi)).ravel()
            self.noise_frac = float(S[top].sum() / m.noise_psd().double().sum())
            self.band_noise_frac = float(S[top].sum() / S.sum())
        self.R = 2 * n_bins + 1


def input_mean(m, seeds):
    z = torch.zeros(1, m.cfg.N, dtype=m.cdtype, device=seeds.device)
    return m.input_field(seeds, z, None)[:, 0]                                 # (B,N)


def input_columns(m, basis):
    """(R,N) complex tangent columns: Re/Im of each kept noise bin, + pump-amplitude jitter."""
    N = m.cfg.N
    nb = basis.bins.numel()
    amp = torch.sqrt(m.noise_psd()[basis.bins] / 2).to(m.cdtype)              # (nb,)
    W = torch.zeros(2 * nb + 1, N, dtype=m.cdtype, device=amp.device)
    r = torch.arange(nb, device=amp.device)
    W = W.index_put((r, basis.bins), amp)
    W = W.index_put((r + nb, basis.bins), 1j * amp)
    pump = torch.exp(-2 * math.log(2) * m.t ** 2 / m.cfg.pump_fwhm ** 2)
    Pf = torch.fft.fft(pump.to(m.cdtype), norm="ortho")
    # pump amplitude = sqrt(1 + pjit*zeta)  ->  d/dzeta at 0 = pjit/2
    return torch.cat([W[:2 * nb], ((0.5 * m.pjit()).to(m.cdtype) * Pf)[None]], 0)


def _branch_lna(m, j, A, W):
    """Learned branch and its real-linear tangent.  A (B,N), W (B,R,N)."""
    bi = m.band_idx
    Ab = A.index_select(-1, bi); Wb = W.index_select(-1, bi)
    p = Ab.real ** 2 + Ab.imag ** 2
    l = torch.log(p + 1e-8)
    dl = 2 * (torch.conj(Ab)[:, None] * Wb).real / (p + 1e-8)[:, None]
    mu = l.mean(-1, keepdim=True); lc = l - mu
    s = torch.sqrt((lc ** 2).mean(-1, keepdim=True) + 1e-5)
    x = lc / s
    dlc = dl - dl.mean(-1, keepdim=True)
    dx = dlc / s[:, None] - lc[:, None] * (lc[:, None] * dlc).mean(-1, keepdim=True) / (s ** 3)[:, None]
    l1, _, l2 = m.branches[j]
    h = l1(x); dh = dx @ l1.weight.T
    u = torch.nn.functional.gelu(h)
    gp = 0.5 * (1 + torch.erf(h / math.sqrt(2))) + h * torch.exp(-0.5 * h ** 2) / SQ2PI
    y = l2(u); dy = (gp[:, None] * dh) @ l2.weight.T
    a, b = y.chunk(2, -1); da, db = dy.chunk(2, -1)
    ta = torch.tanh(a)
    fac = torch.exp(torch.complex(m.cfg.b_amp * ta, b))
    dfac = fac[:, None] * torch.complex(m.cfg.b_amp * (1 - ta ** 2)[:, None] * da, db)
    A = A.index_copy(-1, bi, Ab * fac)
    W = W.index_copy(-1, bi, Wb * fac[:, None] + Ab[:, None] * dfac)
    return A, W


def _seg_lna(m, A, W, k0, k1, H, g, want_traj):
    dz = m.dz
    traj = []
    for k in range(k0, k1):
        A = A * H[k]; W = W * H[k]
        a = torch.fft.ifft(A, norm="ortho"); w = torch.fft.ifft(W, norm="ortho")
        phi = (g[:, k] * dz)[:, None]                                          # (B,1)
        e = torch.exp(1j * phi * (a.real ** 2 + a.imag ** 2))
        w = e[:, None] * (w + (1j * phi * a)[:, None] * (2 * (torch.conj(a)[:, None] * w).real))
        a = a * e
        A = torch.fft.fft(a, norm="ortho"); W = torch.fft.fft(w, norm="ortho")
        if k >= m.k_switch and len(m.branches):
            A, W = _branch_lna(m, k - m.k_switch, A, W)
        if want_traj:
            traj.append(A)
    return A, W, (torch.stack(traj, 0) if want_traj else A.new_zeros(()))


def lna_run(m, A, W, pd, k0=0, k1=None, want_traj=False, ckpt=True):
    """Propagate mean A (B,N) and tangents W (B,R,N) through layers k0..k1-1.
    Returns A, W, traj (n,B,N) of post-layer mean states (or None), logH."""
    k1 = m.K if k1 is None else k1
    logH = m.lin_logH(); H = torch.exp(logH)
    g = m.gamma_eff()[None, :] * pd[:, None]
    seg = m.cfg.ckpt_segment
    trajs = []
    for a0 in range(k0, k1, seg):
        a1 = min(a0 + seg, k1)
        if ckpt and torch.is_grad_enabled():
            A, W, tr = checkpoint(_seg_lna, m, A, W, a0, a1, H, g, want_traj, use_reentrant=False)
        else:
            A, W, tr = _seg_lna(m, A, W, a0, a1, H, g, want_traj)
        if want_traj:
            trajs.append(tr)
    return A, W, (torch.cat(trajs, 0) if want_traj else None), logH


def paths_run(m, Af, pd, k0, k1=None, want_traj=False, ckpt=True):
    """Full nonlinear network on paths Af (B,S,N) through layers k0..k1-1."""
    k1 = m.K if k1 is None else k1
    logH = m.lin_logH(); H = torch.exp(logH)
    g = m.gamma_eff()[None, :] * pd[:, None]
    seg = m.cfg.ckpt_segment
    nt = Af.shape[1] if want_traj else 0
    trajs = []
    for a0 in range(k0, k1, seg):
        a1 = min(a0 + seg, k1)
        if ckpt and torch.is_grad_enabled():
            Af, tr = checkpoint(m._segment, Af, a0, a1, H, g, nt, use_reentrant=False)
        else:
            Af, tr = m._segment(Af, a0, a1, H, g, nt)
        if want_traj:
            trajs.append(tr)
    return Af, (torch.cat(trajs, 0) if want_traj else None), logH


def states_for_del(A_in, traj, logH, k0):
    """Field at the layer boundaries z_k0 .. z_k1 from the pre-layer input and post-layer states.
    A_in (...,N), traj (n, ..., N)  ->  U (n+1, ..., N)."""
    n = traj.shape[0]
    Hh = torch.exp(0.5 * logH[k0:k0 + n])
    shape = (n,) + (1,) * (traj.dim() - 2) + (traj.shape[-1],)
    U = traj * Hh.view(shape)
    return torch.cat([(A_in * torch.exp(0.5 * logH[k0]))[None], U], 0)


def del_fixed_ref(m, U, k0, pd, gP0_ref):
    """In-band relative DEL residual of the midpoint discrete Lagrangian for layers k0..k0+n-1,
    with the Hamiltonian's gamma*P0 FIXED at gP0_ref (not the learned value).
    U: (n+1, B, S, N)."""
    dz = m.dz
    n = U.shape[0] - 1
    a, b = U[:-1], U[1:]
    mid = 0.5 * (a + b)
    kin = -(torch.conj(a) * b).imag.sum(-1)
    Kz = m.K_eff()[k0:k0 + n]
    Hlin = -(Kz[:, None, None, :] * (mid.real ** 2 + mid.imag ** 2)).sum(-1)
    mt = torch.fft.ifft(mid, norm="ortho")
    gref = (gP0_ref * m.att * (1 + m.Bz @ m.gamma_corr))[k0:k0 + n]
    g = gref[:, None] * pd[None, :]
    Hnl = -0.5 * g[:, :, None] * ((mt.real ** 2 + mt.imag ** 2) ** 2).sum(-1)
    Ld = kin - dz * (Hlin + Hnl)
    grad = torch.autograd.grad(Ld.sum(), U, create_graph=True)[0]
    DEL = (0.5 * grad[1:-1] / dz).index_select(-1, m.band_idx)
    dU = (U[2:] - U[:-2]).index_select(-1, m.band_idx)
    scale = (dU.abs() ** 2).mean((0, 2, 3)).detach() / (2 * dz) ** 2          # per case
    per_case = (DEL.abs() ** 2).mean((0, 2, 3)) / (scale + 1e-30)
    return per_case.mean()


def pearson01(mean, cov, eps=1e-20):
    var = torch.diagonal(cov, dim1=1, dim2=2)
    sd = torch.sqrt(var.clamp_min(eps * (mean ** 2).amax(1, keepdim=True) + 1e-300))
    return (cov / (sd[:, :, None] * sd[:, None, :]) + 1) / 2


def _scale(m, idx):
    return (m.gain(idx) * math.exp(-m.alpha * m.cfg.L)).double()


def gauss_stats(m, basis, A, W, idx, det_noise=True):
    """Gaussian intensity statistics at the detector from mean A (B,N) and factor W (B,R,N)."""
    db = basis.dbins
    a = A.index_select(-1, db).to(torch.complex128)
    w = W.index_select(-1, db).to(torch.complex128)
    C = torch.einsum("bri,brj->bij", w, torch.conj(w))
    P = torch.einsum("bri,brj->bij", w, w)
    aa = torch.conj(a)[:, :, None]
    mI = a.real ** 2 + a.imag ** 2 + torch.diagonal(C, dim1=1, dim2=2).real
    covI = 2 * (aa * a[:, None, :] * C + aa * torch.conj(a)[:, None, :] * P).real + C.abs() ** 2 + P.abs() ** 2
    Kd = m.det_matrix().index_select(-1, db).double()                          # (82, nd)
    sc = _scale(m, idx)
    mean = sc[:, None] * (mI @ Kd.T)
    cov = sc[:, None, None] ** 2 * (Kd @ covI @ Kd.T)
    if det_noise:
        cov = cov + torch.exp(2 * m.log_det_noise).double() * torch.eye(Kd.shape[0], dtype=cov.dtype, device=cov.device)
    rmap = pearson01(mean, cov)
    return (mean + m.bg).to(m.rdtype), rmap.to(m.rdtype)


def sigma_points(A, W, r=32, kappa=1.0, n_explicit=0):
    """Top-r directions of the covariance factor (rotation detached) -> (B, 2r+1, N) paths.
    The last n_explicit columns of W are kept as they are (never truncated); the SVD picks the
    top r - n_explicit directions of the others."""
    Wn = W[:, :W.shape[1] - n_explicit] if n_explicit else W
    rn = r - n_explicit
    G = torch.einsum("brn,bsn->brs", Wn, torch.conj(Wn)).real.double()
    ev, V = torch.linalg.eigh(G.detach())
    V = V[:, :, -rn:].flip(-1).detach()                                        # (B,R,rn)
    frac = (ev[:, -rn:].sum(-1) / ev.sum(-1).clamp_min(1e-300))
    cols = torch.einsum("brn,brk->bkn", Wn, V.to(W.dtype))                     # differentiable F.V
    if n_explicit:
        cols = torch.cat([W[:, W.shape[1] - n_explicit:], cols], 1)
    c = math.sqrt(r + kappa)
    pts = torch.cat([A[:, None], A[:, None] + c * cols, A[:, None] - c * cols], 1)
    wts = torch.full((2 * r + 1,), 1 / (2 * (r + kappa)), dtype=torch.float64, device=A.device)
    wts[0] = kappa / (r + kappa)
    return pts, wts, frac


def ut_stats(m, Af, wts, idx, det_noise=True):
    """Unscented statistics of the detected spectra of the sigma paths Af (B,S,N)."""
    S = (m.detect(Af).double()) * _scale(m, idx)[:, None, None]                # (B,S,82)
    mean = (wts[None, :, None] * S).sum(1)
    X = S - mean[:, None]
    cov = torch.einsum("s,bsi,bsj->bij", wts, X, X)
    if det_noise:
        cov = cov + torch.exp(2 * m.log_det_noise).double() * torch.eye(S.shape[-1], dtype=cov.dtype, device=cov.device)
    return (mean + m.bg).to(m.rdtype), pearson01(mean, cov).to(m.rdtype)


def secant_stats(m, basis, Af, wts, idx, r=32, kappa=1.0, det_noise=True):
    """My addition: use the sigma paths as secants.  Mean field = weighted mean of the paths,
    factor columns = (y_+k - y_-k) / (2 sqrt(r+kappa)), then the Gaussian closure."""
    c = math.sqrt(r + kappa)
    mean_f = (wts.to(Af.real.dtype)[None, :, None] * Af).sum(1)
    D = (Af[:, 1:r + 1] - Af[:, r + 1:]) / (2 * c)
    return gauss_stats(m, basis, mean_f, D, idx, det_noise)


TECH_NAMES = ["seed_amp", "seed_phase", "pump_timing_ps", "pump_freq_rad_ps", "pump_width_rel"]
TECH_INIT = [0.02, 0.02, 0.1, 0.01, 0.01]


def tech_columns(m, seeds, log_sig):
    """My addition ('sigma_plus'): technical-noise tangent columns, each with a learnable std.
    Per case (B,7,N): amplitude and phase jitter of each seed, pump timing, pump centre
    frequency and pump duration jitter."""
    cfg = m.cfg; t = m.t
    sig = torch.exp(log_sig)
    lam_s, phi_s = seeds[:, :2], seeds[:, 2:4]
    env_s = torch.exp(-2 * math.log(2) * t ** 2 / cfg.seed_fwhm ** 2)
    f0 = 299792.458 / cfg.lam0
    Om_s = 2 * math.pi * (299792.458 / lam_s - f0)
    amp_s = torch.sqrt(m.seed_level(lam_s))
    phase = -Om_s[:, :, None] * t[None, None, :] + phi_s[:, :, None]
    Sf = torch.fft.fft((amp_s[:, :, None] * env_s[None, None, :]) * torch.exp(1j * phase.to(m.rdtype)), norm="ortho")  # (B,2,N)
    pump = torch.exp(-2 * math.log(2) * t ** 2 / cfg.pump_fwhm ** 2)
    k = 4 * math.log(2) / cfg.pump_fwhm ** 2
    ft = lambda x: torch.fft.fft(x.to(m.cdtype), norm="ortho")
    pc = torch.stack([sig[2] * ft(-k * t * pump), sig[3] * ft(-1j * t * pump), sig[4] * ft(k * t ** 2 * pump)], 0)  # (3,N)
    return torch.cat([sig[0] * Sf, sig[1] * 1j * Sf, pc[None].expand(seeds.shape[0], -1, -1)], 1)


class StatModel:
    """mode in {'lna', 'sigma', 'sigma_gauss', 'sigma_plus'}."""

    def __init__(self, m, gP0_ref, mode="lna", k_star=None, r=32, kappa=1.0, n_bins=128):
        self.m, self.mode, self.gP0_ref = m, mode, gP0_ref
        self.basis = Basis(m, gP0_ref, n_bins)
        self.k_star = m.k_switch if k_star is None else k_star
        self.r, self.kappa = r, kappa
        self.extra = None
        if mode == "sigma_plus":
            self.extra = torch.nn.Parameter(torch.log(torch.tensor(TECH_INIT, dtype=m.rdtype, device=m.t.device)))

    def __call__(self, seeds, idx, want_del=False, ckpt=True):
        m = self.m
        pd = m.pump_drift(idx)
        A0 = input_mean(m, seeds)
        W0 = input_columns(m, self.basis)[None].expand(seeds.shape[0], -1, -1)
        out = dict(pd=pd)
        if self.mode == "lna":
            A, W, traj, logH = lna_run(m, A0, W0, pd, want_traj=want_del, ckpt=ckpt)
            out["spec"], out["map"] = gauss_stats(m, self.basis, A, W, idx)
            if want_del:
                U = states_for_del(A0, traj, logH, 0)[:, :, None, :]           # (K+1,B,1,N)
                out["del"] = del_fixed_ref(m, U, 0, pd, self.gP0_ref)
            out["growth"] = 0.5 * torch.log((W.detach().abs() ** 2).sum((1, 2)) / (W0.detach().abs() ** 2).sum((1, 2))).mean()
            return out
        ks = self.k_star
        nx = 0
        if self.mode == "sigma_plus":
            # explicit columns (kept, never truncated): pump jitter + 7 technical-noise columns
            W0 = torch.cat([W0[:, :-1], W0[:, -1:], tech_columns(m, seeds, self.extra)], 1)
            nx = 8
        A, W, traj1, logH = lna_run(m, A0, W0, pd, k1=ks, want_traj=want_del, ckpt=ckpt)
        pts, wts, frac = sigma_points(A, W, self.r, self.kappa, nx)
        Af, traj2, _ = paths_run(m, pts, pd, ks, want_traj=want_del, ckpt=ckpt)
        if self.mode in ("sigma", "sigma_plus"):
            out["spec"], out["map"] = ut_stats(m, Af, wts, idx)
        else:
            out["spec"], out["map"] = secant_stats(m, self.basis, Af, wts, idx, self.r, self.kappa)
        out["frac"] = frac.mean()
        if want_del:
            d = del_fixed_ref(m, states_for_del(pts, traj2, logH, ks), ks, pd, self.gP0_ref)   # each path
            if ks > 1:
                U1 = states_for_del(A0, traj1, logH, 0)[:, :, None, :]
                d = (d * (m.K - ks) + del_fixed_ref(m, U1, 0, pd, self.gP0_ref) * ks) / m.K
            out["del"] = d
        return out
