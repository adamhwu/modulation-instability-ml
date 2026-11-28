"""v5: multi-resolution, communicating, multi-step DEL physics network, trained from scratch.

    python src/train_v5.py --name a_s0  --arm a  --seed 0
    python src/train_v5.py --name b1_s0 --arm b1 --seed 0
    python src/train_v5.py --name b2_s0 --arm b2 --seed 0
    python src/train_v5.py --name c_s0  --arm c  --seed 0        # needs results_v5/surprise_a.json
    python src/train_v5.py --name d_s0  --arm d  --seed 0        # b2 with ONE shared parameter set
    python src/train_v5.py --name e_s0  --arm e  --seed 0        # b2 with dL_r = 0

Arms
  a   single route, 77 uniform layers, single-scale DEL.
  b1  routes R1/R2/R3 = 77/39/20 uniform layers over the same 385 m, same noise draw per shot;
      per-route DEL at its own spacing with a learned effective Lagrangian; intergrid consistency at
      the 20 sync points; field-level output combination with softmax weights in 8 frequency regions.
  b2  b1 + communication gates at the sync points.
  c   a + shot splitting (x2) at the two highest step-doubling-surprise boundaries (128 -> 512 shots).
  d/e ablations of b2 (shared parameters / no learned effective Lagrangian).

From scratch = nominal physics (beta2, beta3, gamma, loss), input noise / seed level / detector at
the v2 config initial values, every learned correction, filter and branch at zero, plus the v3
stability settings (fixed-reference DEL lambda 0.1 in the MI band and the gamma*P0 prior around the
reference).  256 Monte Carlo shots, batch 4, 3,000 steps, the same schedule for every arm:
300 warm-up steps with only the shared calibration parameters, then everything; cosine decay over
the last 30%.  Model selection on the non-band val cases only.  Resumes from its checkpoint.

Step form (every route): true boundary state -> L(h/2) N(h) branch(h) L(h/2) -> true boundary state
(Strang).  A route layer that contains a sync point is taken as two sub-steps (fractions f, 1-f of
the same layer's operators), so every route has a true state exactly at every sync point.
"""
import os, sys, json, time, math, argparse
from fractions import Fraction
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v4_common as C4
from v5_common import V5, CK5, DEV, GP0_REF, GP0_PRIOR_SIGMA
from physics import MIModel, PhysConfig, bspline_basis, shot_stats
from train import LR, CLIP, atomic_save, draw_xi, rmse, Logger

V2CFG = os.path.join(C.ROOT, "results_v2", "ABC_s0", "config.json")
V1A = os.path.join(C.ROOT, "results", "A", "learned_params.json")
N_SYNC = 20
N_REG = 8
EVAL_SHOTS, FINAL_SHOTS = 512, 1024
LR_NEW = dict(out_logits=1e-2, gate_theta=2e-2, dl_c=2e-3, dl_d=2e-3, kick_db=5e-2)
W_DL, W_TIE, LAM_DEL = 1e-2, 1e-1, 0.1
ARMS = dict(a=dict(Ks=[77]), b1=dict(Ks=[77, 39, 20]), b2=dict(Ks=[77, 39, 20], gates=True),
            c=dict(Ks=[77], split=True), d=dict(Ks=[77, 39, 20], gates=True, shared=True),
            e=dict(Ks=[77, 39, 20], gates=True, no_dl=True))


def base_cfg():
    cfgd = dict(json.load(open(V2CFG))["cfg"])
    cfgd.update(n_layers=77, gP0_init=GP0_REF)            # gamma*P0 starts at the v3 reference (assumption 95)
    return cfgd


class ParamSet(nn.Module):
    """Learned corrections of one route (or shared by all routes): structured z-splines for
    dispersion and Kerr, free per-layer log-filters and Kerr scale, learned branch from 1/3 depth.
    Filters and branch log-factors are scaled by 154/K so that the capacity per metre equals the
    2.5 m layers of v2-v4."""

    def __init__(self, cfg, K, nb):
        super().__init__()
        self.K, self.ratio = K, 154.0 / K
        self.disp_corr = nn.Parameter(torch.zeros(cfg.n_z_knots, 3))
        self.gamma_corr = nn.Parameter(torch.zeros(cfg.n_z_knots))
        M = cfg.c_taps
        self.c_wr = nn.Parameter(torch.zeros(K, 2 * M + 1))
        self.c_wi = nn.Parameter(torch.zeros(K, 2 * M + 1))
        self.c_rho = nn.Parameter(torch.zeros(K))
        self.k_switch = int(round(cfg.b_switch_frac * K))
        nlay = K - self.k_switch
        self.branches = nn.ModuleList()
        for j in range(nlay):
            h = int(round(cfg.b_h0 + (cfg.b_h1 - cfg.b_h0) * j / max(nlay - 1, 1)))
            l1, l2 = nn.Linear(nb, h), nn.Linear(h, 2 * nb)
            nn.init.zeros_(l2.weight); nn.init.zeros_(l2.bias)
            self.branches.append(nn.Sequential(l1, nn.GELU(), l2))

    def branch_eval(self, i, x):
        return self.branches[i](x)

    def penalty(self):
        p = 1e-2 * (self.disp_corr ** 2).mean() + 1e-2 * (self.gamma_corr ** 2).mean()
        p = p + 1e-2 * ((self.c_wr ** 2).mean() + (self.c_wi ** 2).mean()) + 1e-2 * (self.c_rho ** 2).mean()
        return p + 1e-6 * sum((q ** 2).sum() for q in self.branches.parameters())


class ParamSetB(nn.Module):
    """Same corrections as ParamSet, with the branch MLPs stored as stacked, zero-padded tensors
    (hidden width padded to b_h1 and masked), so several routes' branches run in one batched call.
    Function class, initialisation and per-layer clipping are identical to ParamSet."""

    def __init__(self, cfg, K, nb):
        super().__init__()
        self.K, self.ratio = K, 154.0 / K
        self.disp_corr = nn.Parameter(torch.zeros(cfg.n_z_knots, 3))
        self.gamma_corr = nn.Parameter(torch.zeros(cfg.n_z_knots))
        M = cfg.c_taps
        self.c_wr = nn.Parameter(torch.zeros(K, 2 * M + 1))
        self.c_wi = nn.Parameter(torch.zeros(K, 2 * M + 1))
        self.c_rho = nn.Parameter(torch.zeros(K))
        self.k_switch = int(round(cfg.b_switch_frac * K))
        nlay = K - self.k_switch
        H = cfg.b_h1
        W1 = torch.zeros(nlay, nb, H); b1 = torch.zeros(nlay, H); mask = torch.zeros(nlay, H)
        bound = 1.0 / math.sqrt(nb)
        for j in range(nlay):
            h = int(round(cfg.b_h0 + (cfg.b_h1 - cfg.b_h0) * j / max(nlay - 1, 1)))
            W1[j, :, :h] = (torch.rand(nb, h) * 2 - 1) * bound
            b1[j, :h] = (torch.rand(h) * 2 - 1) * bound
            mask[j, :h] = 1.0
        self.bW1 = nn.Parameter(W1); self.bb1 = nn.Parameter(b1)
        self.bW2 = nn.Parameter(torch.zeros(nlay, H, 2 * nb)); self.bb2 = nn.Parameter(torch.zeros(nlay, 2 * nb))
        self.register_buffer("bmask", mask, persistent=False)

    def branch_eval(self, i, x):
        h = F.gelu(x @ self.bW1[i] + self.bb1[i]) * self.bmask[i]
        return h @ self.bW2[i] + self.bb2[i]

    def penalty(self):
        p = 1e-2 * (self.disp_corr ** 2).mean() + 1e-2 * (self.gamma_corr ** 2).mean()
        p = p + 1e-2 * ((self.c_wr ** 2).mean() + (self.c_wi ** 2).mean()) + 1e-2 * (self.c_rho ** 2).mean()
        return p + 1e-6 * sum((q ** 2).sum() for q in (self.bW1, self.bb1, self.bW2, self.bb2))


class Route(nn.Module):
    """K uniform layers over L, reading parameter set `pi` through the overlap matrix O (K, K_P)."""

    def __init__(self, base, K, pi, KP, n_dl=8):
        super().__init__()
        cfg = base.cfg
        self.K, self.pi, self.dz = K, pi, cfg.L / K
        dev, rd = base.t.device, base.rdtype
        zm = (np.arange(K) + 0.5) * self.dz
        buf = lambda n, a, dt=rd: self.register_buffer(n, torch.as_tensor(np.asarray(a), dtype=dt, device=dev), persistent=False)
        buf("Bz", bspline_basis(zm, cfg.n_z_knots, 0.0, cfg.L))
        buf("att", np.exp(-base.alpha * zm))
        lo = np.arange(K)[:, None] * self.dz; hi = lo + self.dz
        plo = np.arange(KP)[None, :] * (cfg.L / KP); phi = plo + cfg.L / KP
        O = np.clip(np.minimum(hi, phi) - np.maximum(lo, plo), 0, None) / (cfg.L / KP)
        O[O < 1e-9] = 0.0
        buf("O", O); buf("Osum", O.sum(1))
        self.O_np = O
        # learned effective Lagrangian: dL = h [sum_w c(w)|u|^2 + d sum_t |u|^4], c = scale * spline, d = delta * g_ref / 2
        self.dl_c = nn.Parameter(torch.zeros(n_dl, device=dev))
        self.dl_d = nn.Parameter(torch.zeros((), device=dev))
        fb = (base.Om / (2 * math.pi)).index_select(0, base.band_idx).cpu().numpy()
        buf("Bdl", bspline_basis(fb, n_dl, float(fb.min()), float(fb.max())))
        self.dl_scale = abs(cfg.beta2) / 2 * base.Om_ref ** 2

    def set_subs(self, subs, seg_ranges):
        self.sub_k = [s[0] for s in subs]; self.sub_f = [float(s[1]) for s in subs]; self.sub_end = [s[2] for s in subs]
        self.seg_ranges = seg_ranges
        dev = self.Bz.device
        self.register_buffer("sub_k_t", torch.tensor(self.sub_k, dtype=torch.long, device=dev), persistent=False)
        self.register_buffer("sub_f_t", torch.tensor(self.sub_f, dtype=self.Bz.dtype, device=dev), persistent=False)

    def dl_curve(self, base):
        c = base.Knom.new_zeros(base.cfg.N)
        return c.index_copy(0, base.band_idx, self.dl_scale * (self.Bdl @ self.dl_c))

    def ops(self, model, pd, detach=False):
        """detach=True (coarse routes): the shared calibration (gamma*P0, pump drift) enters as a constant,
        so this route sends no gradient to the shared physical parameters (assumption 105)."""
        base, ps = model.base, model.psets[self.pi]
        gP0 = base.gP0().detach() if detach else base.gP0()
        if detach:
            pd = pd.detach()
        Keff = base.Knom[None, :] + (self.Bz @ ps.disp_corr) @ base.disp_basis            # (K, N)
        cr = ps.ratio * (ps.c_wr @ model.fir_cos - ps.c_wi @ model.fir_sin)
        ci = ps.ratio * (ps.c_wr @ model.fir_sin + ps.c_wi @ model.fir_cos)
        logH = torch.complex(self.O @ cr, Keff * self.dz + self.O @ ci)                   # per full layer
        gfac = 1 + self.Bz @ ps.gamma_corr
        rho = (self.O @ ps.c_rho) / self.Osum
        g = gP0 * self.att * gfac * torch.exp(rho)
        gref = GP0_REF * self.att * gfac
        f, k = self.sub_f_t, self.sub_k_t
        Hh = torch.exp(0.5 * f[:, None] * logH[k])                                        # (n_sub, N)
        gdz = (g[k] * f * self.dz)[None, :] * pd[:, None]                                 # (B, n_sub)
        return dict(Keff=Keff, gref=gref, g=g, Hh=Hh, gdz=gdz, logH=logH, pd=pd)


def build_plan(Ks, split_bounds):
    """-> per route: flat sub-step list [(layer, fraction, ends_layer)], per-segment ranges; segment info."""
    R = len(Ks)
    subs = [[] for _ in Ks]; ranges = [[] for _ in Ks]; segs = []
    if R == 1:
        K = Ks[0]
        cuts = sorted(set(list(range(4, K, 4)) + list(split_bounds) + [K]))
        k0 = 0
        for k1 in cuts:
            a = len(subs[0])
            subs[0] += [(k, 1.0, True) for k in range(k0, k1)]
            ranges[0].append((a, len(subs[0])))
            segs.append(dict(sync=None, split=(split_bounds.index(k1) if k1 in split_bounds else None), z=k1 / K))
            k0 = k1
        return subs, ranges, segs
    for s in range(1, N_SYNC + 1):
        za, zc = Fraction(s - 1, N_SYNC), Fraction(s, N_SYNC)
        for r, K in enumerate(Ks):
            pts = sorted(set([za, zc] + [Fraction(k, K) for k in range(K + 1) if za < Fraction(k, K) < zc]))
            a = len(subs[r])
            for z0, z1 in zip(pts[:-1], pts[1:]):
                k = int(math.floor((z0 + z1) / 2 * K))
                subs[r].append((k, float((z1 - z0) * K), (z1 * K).denominator == 1))
            ranges[r].append((a, len(subs[r])))
        segs.append(dict(sync=s - 1, split=None, z=float(zc)))
    return subs, ranges, segs


class MRModel(nn.Module):
    def __init__(self, det_lam, arm, split_bounds=(), device=DEV, noise_init="v2"):
        super().__init__()
        A = ARMS[arm]
        self.arm, self.Ks = arm, list(A["Ks"])
        self.R = len(self.Ks)
        self.gates_on = bool(A.get("gates")); self.shared = bool(A.get("shared")); self.no_dl = bool(A.get("no_dl"))
        self.split_bounds = list(split_bounds) if A.get("split") else []
        self.cons_mode = "shot"
        cfg = PhysConfig(**base_cfg())
        self.base = MIModel(cfg, det_lam, "A", device)
        base = self.base
        base.disp_corr.requires_grad_(False); base.gamma_corr.requires_grad_(False)      # unused: corrections live in the ParamSets
        if noise_init == "v2":
            # input noise (level and spectral shape) at the values v2 started from = the v1 A state (assumption 95)
            v1 = json.load(open(V1A, encoding="utf-8"))
            with torch.no_grad():
                base.noise_db.fill_(float(v1["noise_db"]))
                base.noise_shape.copy_(torch.tensor(v1["noise_shape"], dtype=base.rdtype, device=base.noise_shape.device))
        self.cfg = cfg
        nb = base.nb
        M = cfg.c_taps
        f = np.fft.fftfreq(cfg.N, d=base.dt)
        ang = -2 * np.pi * np.outer(np.arange(-M, M + 1), f) * base.dt
        self.register_buffer("fir_cos", torch.as_tensor(np.cos(ang), dtype=base.rdtype, device=device), persistent=False)
        self.register_buffer("fir_sin", torch.as_tensor(np.sin(ang), dtype=base.rdtype, device=device), persistent=False)
        PS = ParamSetB if self.R > 1 else ParamSet
        if self.shared:
            self.psets = nn.ModuleList([PS(cfg, self.Ks[0], nb)])
            self.routes = nn.ModuleList([Route(base, K, 0, self.Ks[0]) for K in self.Ks])
        else:
            self.psets = nn.ModuleList([PS(cfg, K, nb) for K in self.Ks])
            self.routes = nn.ModuleList([Route(base, K, r, K) for r, K in enumerate(self.Ks)])
        self.joint = self.R > 1                                                            # batched joint steps (same maths as the per-route loop)
        subs, ranges, self.segs = build_plan(self.Ks, self.split_bounds)
        for r, rt in enumerate(self.routes):
            rt.set_subs(subs[r], ranges[r])
            ps = self.psets[rt.pi]
            rt.br = [[(i - ps.k_switch, float(rt.O_np[k, i]) * ps.ratio) for i in np.nonzero(rt.O_np[k])[0] if i >= ps.k_switch]
                     for k in range(rt.K)]
        if self.no_dl or self.R == 1:
            for rt in self.routes:
                rt.dl_c.requires_grad_(False); rt.dl_d.requires_grad_(False)
        if self.R > 1:
            init = torch.zeros(self.R, N_REG); init[0] = 3.0                                # fine-dominant
            self.out_logits = nn.Parameter(init)
            self.gate_theta = nn.Parameter(torch.full((self.R, N_SYNC), -6.0), requires_grad=self.gates_on)
            # 8 frequency regions = 8 knots across the detector's true wavelength range, linear interpolation
            lam = base.lam_np.astype(np.float64); dl = base.det_lam.cpu().numpy().astype(np.float64) + cfg.det_shift_init
            kn = np.linspace(dl.min(), dl.max(), N_REG)
            x = np.clip((lam - kn[0]) / (kn[1] - kn[0]), 0, N_REG - 1 - 1e-9)
            i0 = np.floor(x).astype(int); fr = x - i0
            Bw = np.zeros((cfg.N, N_REG)); Bw[np.arange(cfg.N), i0] = 1 - fr; Bw[np.arange(cfg.N), i0 + 1] = fr
            self.register_buffer("Bw", torch.as_tensor(Bw, dtype=base.rdtype, device=device), persistent=False)
            self.region_nm = kn.tolist()
        if self.split_bounds:
            self.kick_db = nn.Parameter(torch.full((len(self.split_bounds),), -40.0))
        if self.R > 1:
            self._build_joint(device)
        self.to(device)

    def _build_joint(self, device):
        """Joint-step plan: inside a sync segment the routes are independent, so sub-step t of every
        route that still has one is done in ONE stacked tensor step (R1 has the most sub-steps, then
        R2, then R3, so the active routes are always a prefix).  96 joint steps instead of 174."""
        R = self.R
        sub_off = np.cumsum([0] + [len(rt.sub_k) for rt in self.routes])
        ps_off = np.cumsum([0] + [ps.bW1.shape[0] for ps in self.psets])
        jH, jbi, jbs, jbw = [], [], [], []
        self.jplan = []
        for s in range(N_SYNC):
            rng = [rt.seg_ranges[s] for rt in self.routes]
            n = [b - a for a, b in rng]
            assert all(n[r] >= n[r + 1] for r in range(R - 1)), n
            steps = []
            for t in range(n[0]):
                m = sum(1 for r in range(R) if n[r] > t)
                js = dict(o=len(jH), m=m, bo=len(jbi), rec=[], fin=[r for r in range(m) if n[r] == t + 1], defer=[])
                slots = []
                for r in range(m):
                    rt = self.routes[r]; j = rng[r][0] + t
                    jH.append(int(sub_off[r] + j))
                    for i, w in rt.br[rt.sub_k[j]]:
                        jbi.append(int(ps_off[rt.pi] + i)); jbs.append(r); jbw.append(w * rt.sub_f[j]); slots.append(r)
                    if rt.sub_end[j]:
                        (js["defer"] if n[r] == t + 1 else js["rec"]).append(r)      # a layer end at the sync point is recorded after the gate
                js["q"] = len(slots); js["ident"] = slots == list(range(m))
                steps.append(js)
            self.jplan.append(steps)
        self.register_buffer("jH_idx", torch.tensor(jH, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("jb_idx", torch.tensor(jbi, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("jb_slot", torch.tensor(jbs, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("jb_w", torch.tensor(jbw, dtype=self.base.rdtype, device=device), persistent=False)

    def _run_joint(self, states, ops, n_traj, trajs):
        base = self.base; band = base.band_idx; nb = base.nb; R = self.R
        Hseq = torch.cat([o["Hh"] for o in ops], 0)[self.jH_idx]                           # (174, N)
        Gseq = torch.cat([o["gdz"] for o in ops], 1)[:, self.jH_idx].T                     # (174, B)
        W1 = torch.cat([ps.bW1 for ps in self.psets], 0)[self.jb_idx]; b1 = torch.cat([ps.bb1 for ps in self.psets], 0)[self.jb_idx]
        W2 = torch.cat([ps.bW2 for ps in self.psets], 0)[self.jb_idx]; b2 = torch.cat([ps.bb2 for ps in self.psets], 0)[self.jb_idx]
        mask = torch.cat([ps.bmask for ps in self.psets], 0)[self.jb_idx]
        B, S = states[0].shape[0], states[0].shape[1]
        cons = []
        for s in range(N_SYNC):
            X = torch.stack(states, 0)                                                     # (R, B, S, N)
            defer = []
            for js in self.jplan[s]:
                m, o, q = js["m"], js["o"], js["q"]
                if X.shape[0] != m:
                    X = X[:m]
                h = Hseq[o:o + m][:, None, None, :]
                X = X * h
                A = torch.fft.ifft(X, norm="ortho")
                A = A * torch.exp(1j * Gseq[o:o + m][:, :, None, None] * (A.real ** 2 + A.imag ** 2))
                X = torch.fft.fft(A, norm="ortho")
                if q:
                    bo = js["bo"]
                    Xb = X.index_select(-1, band)
                    x = F.layer_norm(torch.log(Xb.real ** 2 + Xb.imag ** 2 + 1e-8), (nb,)).reshape(m, B * S, nb)
                    xin = x if js["ident"] else x.index_select(0, self.jb_slot[bo:bo + q])
                    hd = F.gelu(torch.baddbmm(b1[bo:bo + q, None, :], xin, W1[bo:bo + q])) * mask[bo:bo + q, None, :]
                    y = torch.baddbmm(b2[bo:bo + q, None, :], hd, W2[bo:bo + q])
                    a_, b_ = y.chunk(2, -1)
                    lf = self.jb_w[bo:bo + q, None, None] * torch.complex(self.cfg.b_amp * torch.tanh(a_), b_)
                    if not js["ident"]:
                        lf = torch.zeros(m, B * S, nb, dtype=lf.dtype, device=lf.device).index_add(0, self.jb_slot[bo:bo + q], lf)
                    X = X.index_copy(-1, band, Xb * torch.exp(lf.view(m, B, S, nb)))
                X = X * h
                if n_traj:
                    for r in js["rec"]:
                        trajs[r].append(X[r][:, :n_traj][None])
                defer += js["defer"]
                for r in js["fin"]:
                    states[r] = X[r]
            states, c = self._sync(states, s)
            cons.append(c)
            if n_traj:
                for r in defer:
                    trajs[r].append(states[r][:, :n_traj][None])
        return states, cons

    # ------------------------------------------------------------------ helpers
    @property
    def n_split(self):
        return len(self.split_bounds)

    def draw_bank(self, S, gen):
        """Noise bank for S FINAL shots: input/detector noise rows + the model-error kicks (arm c)."""
        bank = dict(xi=draw_xi(S, self.cfg.N, gen))
        S0 = S // (2 ** self.n_split)
        kicks = []
        for i in range(self.n_split):
            n = S0 * 2 ** (i + 1)
            kicks.append((torch.complex(torch.randn(n, self.base.nb, generator=gen), torch.randn(n, self.base.nb, generator=gen)) / math.sqrt(2)).to(DEV))
        bank["kick"] = kicks
        return bank

    def gates(self):
        if self.R == 1 or not self.gates_on:
            return None
        return 0.5 * torch.sigmoid(self.gate_theta)

    def weights(self):
        return torch.softmax(self.out_logits @ self.Bw.T, 0)                               # (R, N)

    def region_weights(self):
        return torch.softmax(self.out_logits, 0)                                           # (R, 8)

    def _sub(self, r, Af, j, Hh, gdz):
        rt = self.routes[r]; ps = self.psets[rt.pi]; base = self.base
        k, f = rt.sub_k[j], rt.sub_f[j]
        h = Hh[j]
        Af = Af * h
        A = torch.fft.ifft(Af, norm="ortho")
        A = A * torch.exp(1j * gdz[:, j, None, None] * (A.real ** 2 + A.imag ** 2))
        Af = torch.fft.fft(A, norm="ortho")
        br = rt.br[k]
        if br:
            Ab = Af.index_select(-1, base.band_idx)
            x = F.layer_norm(torch.log(Ab.real ** 2 + Ab.imag ** 2 + 1e-8), (base.nb,))
            lf = 0
            for i, w in br:
                a, b = ps.branch_eval(i, x).chunk(2, -1)
                lf = lf + (w * f) * torch.complex(self.cfg.b_amp * torch.tanh(a), b)
            Af = Af.index_copy(-1, base.band_idx, Ab * torch.exp(lf))
        return Af * h

    def _sync(self, states, si):
        """Consistency residual (before the gates) and communication at sync point si.
        In both pairs, (R1, R3) and (R2, R3), the finer route is a constant target (teacher): the
        penalty trains only the coarsest route (assumption 105)."""
        R = self.R; band = self.base.band_idx
        Ub = [u.index_select(-1, band) for u in states]
        pw = [(u.real ** 2 + u.imag ** 2).mean(1) for u in Ub]                             # (B, nb) shot-mean power per bin
        cs = []
        for r in range(R - 1):
            a = Ub[r].detach()
            if self.cons_mode == "mean":                                                   # extra: only the shot-mean (coherent) field must agree
                d = a.mean(1) - Ub[R - 1].mean(1)
                num = d.real ** 2 + d.imag ** 2
            else:
                d = a - Ub[R - 1]
                num = (d.real ** 2 + d.imag ** 2).mean(1)
            den = 0.5 * (pw[r] + pw[R - 1]).detach()
            cs.append((num / (den + 1e-12)).mean())
        g = self.gates()
        if g is not None:
            # A_r <- A_r + g_r (mean of the other routes - A_r), all from the pre-gate states.  A route
            # hears every FINER route as a constant (teacher signal) and every coarser route with full
            # gradient, so no penalty of a coarser route can change a finer route or the shared calibration.
            det = [u.detach() for u in states]
            new = []
            for r, u in enumerate(states):
                oth = None
                for q_ in range(R):
                    if q_ == r:
                        continue
                    v = det[q_] if q_ < r else states[q_]
                    oth = v if oth is None else oth + v
                new.append(u + g[r, si] * (oth / (R - 1) - u))
            states = new
        return states, torch.stack(cs)

    def _segment(self, s, n_traj, *args):
        R = self.R
        states = list(args[:R]); Hhs = args[R:2 * R]; gdzs = args[2 * R:3 * R]
        seg = self.segs[s]
        trs = [[] for _ in range(R)]
        defer = [False] * R
        for r in range(R):
            rt = self.routes[r]
            a, b = rt.seg_ranges[s]
            Af = states[r]
            for j in range(a, b):
                Af = self._sub(r, Af, j, Hhs[r], gdzs[r])
                if n_traj and rt.sub_end[j]:
                    if j == b - 1 and seg["sync"] is not None:
                        defer[r] = True                                                    # record after the gate
                    else:
                        trs[r].append(Af[:, :n_traj])
            states[r] = Af
        cons = states[0].new_zeros(max(R - 1, 1), dtype=self.base.rdtype)
        if seg["sync"] is not None:
            states, cons = self._sync(states, seg["sync"])
        for r in range(R):
            if defer[r]:
                trs[r].append(states[r][:, :n_traj])
        tr_out = tuple(torch.stack(t, 0) if t else states[0].new_zeros(()) for t in trs)
        return tuple(states) + tr_out + (cons,)

    # ------------------------------------------------------------------ forward
    def forward(self, seeds, idx, bank, n_traj=0, use_ckpt=True, A0=None, per_route=False, fields_only=False, want_r1=False):
        base, cfg = self.base, self.cfg
        N = cfg.N; P = base.det_lam.shape[0]; R = self.R
        xi = bank["xi"]
        S = xi.shape[0]; S0 = S // (2 ** self.n_split)
        pd = base.pump_drift(idx)
        if A0 is None:
            zeta = xi[:S0, N].imag * math.sqrt(2.0)
            A0 = base.input_field(seeds, xi[:S0, :N], zeta)
        # coarse routes read the shared calibration and the input field as constants: only the fine
        # route R1 sends gradients to the shared physical parameters (assumption 105)
        ops = [rt.ops(self, pd, detach=(r > 0)) for r, rt in enumerate(self.routes)]
        states = [A0] + [A0.detach()] * (R - 1)
        trajs = [[u[:, :n_traj][None]] for u in states] if n_traj else None
        pieces = []                                                                        # arm c: (U_piece, k0)
        k_piece = 0
        cons = []
        if self.joint:
            states, cons = self._run_joint(states, ops, n_traj, trajs)
        for s, seg in enumerate(() if self.joint else self.segs):
            args = states + [o["Hh"] for o in ops] + [o["gdz"] for o in ops]
            if use_ckpt and torch.is_grad_enabled():
                out = checkpoint(self._segment, s, n_traj, *args, use_reentrant=False)
            else:
                out = self._segment(s, n_traj, *args)
            states = list(out[:R])
            if n_traj:
                for r in range(R):
                    if out[R + r].ndim:
                        trajs[r].append(out[R + r])
            if seg["sync"] is not None:
                cons.append(out[2 * R])
            if seg["split"] is not None:
                i = seg["split"]; band = base.band_idx
                A = states[0]
                Ab = A.index_select(-1, band)
                pw = (Ab.real ** 2 + Ab.imag ** 2).mean(1, keepdim=True).detach()          # (B, 1, nb)
                sig = torch.sqrt(10 ** (self.kick_db[i] / 10) * pw)
                Ab2 = torch.cat([Ab, Ab], 1) + sig * bank["kick"][i][None]
                states = [torch.cat([A, A], 1).index_copy(-1, band, Ab2)]
                if n_traj:
                    kb = self.split_bounds[i]
                    pieces.append((torch.cat(trajs[0], 0), k_piece)); k_piece = kb
                    trajs[0] = [states[0][:, :n_traj][None]]
        out = dict(pd=pd, states=states, ops=ops)
        if cons:
            out["cons"] = torch.stack(cons, 0)                                             # (20, R-1)
        if R > 1:
            w = self.weights().to(states[0].dtype)
            Aout = states[0] * w[0]
            for r in range(1, R):
                Aout = Aout + states[r] * w[r]
        else:
            Aout = states[0]
        out["Aout"] = Aout
        if n_traj:
            out["U"] = [torch.cat(t, 0) for t in trajs]
            if self.n_split:
                pieces.append((out["U"][0], k_piece)); out["pieces"] = pieces
        if fields_only:
            return out
        sc = (base.gain(idx) * math.exp(-base.alpha * cfg.L))[:, None, None]
        eta = torch.exp(base.log_det_noise) * (xi[:, N:N + P].real * math.sqrt(2.0))[None]

        def stats(Af):
            Sd = base.detect(Af) * sc + eta
            mean, rmap = shot_stats(Sd)                                                    # all final shots carry equal weight 1/S
            return mean + base.bg, rmap
        out["spec"], out["map"] = stats(Aout)
        if want_r1 and R > 1:
            out["r1_stats"] = stats(states[0])                                             # fine route alone (extra: anchor loss)
        if per_route and R > 1:
            out["route_stats"] = [stats(u) for u in states]
        return out

    # ------------------------------------------------------------------ losses
    def del_terms(self, o):
        """Per-route relative DEL residual at the route's own spacing with its effective Lagrangian."""
        base = self.base
        res = []
        for r, rt in enumerate(self.routes):
            Kz = o["ops"][r]["Keff"] + rt.dl_curve(base)[None, :]
            gz = o["ops"][r]["gref"] * (1 + rt.dl_d)
            h = torch.full((rt.K,), rt.dz, dtype=base.rdtype, device=Kz.device)
            if self.n_split:
                tot, nn_ = 0.0, 0
                for U, k0 in o["pieces"]:
                    n = U.shape[0] - 1
                    if n < 2:
                        continue
                    tot = tot + (n - 1) * C4.del_general(U, h[k0:k0 + n], Kz[k0:k0 + n], gz[k0:k0 + n], o["pd"], base.band_idx)
                    nn_ += n - 1
                res.append(tot / max(nn_, 1))
            else:
                res.append(C4.del_general(o["U"][r], h, Kz, gz, o["ops"][r]["pd"], base.band_idx))
        return res

    def penalties(self):
        p = dict(self.base.correction_penalty())
        p["psets"] = sum(ps.penalty() for ps in self.psets)
        if len(self.psets) > 1:
            dm = torch.stack([ps.disp_corr for ps in self.psets]); gm = torch.stack([ps.gamma_corr for ps in self.psets])
            p["tie"] = W_TIE * (((dm - dm.mean(0, keepdim=True)) ** 2).mean() + ((gm - gm.mean(0, keepdim=True)) ** 2).mean()) * len(self.psets)
        if self.R > 1 and not self.no_dl:
            p["dl"] = W_DL * sum((rt.dl_c ** 2).mean() + rt.dl_d ** 2 for rt in self.routes)
        p["gP0_ref"] = 1e-2 * ((self.base.log_gP0 - math.log(GP0_REF)) / GP0_PRIOR_SIGMA) ** 2
        return p


# ------------------------------------------------------------------------------- training utils
def make_opt(model):
    calib_ids = {id(p) for p in model.base.param_groups()["calib"]}
    groups = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = n.split(".")[-1]
        if ".branches." in n or key in ("bW1", "bb1", "bW2", "bb2"):
            lr = LR["branch"]
        elif key in LR_NEW:
            lr = LR_NEW[key]
        elif key in LR:
            lr = LR[key]
        else:
            raise KeyError(n)
        groups.append(dict(params=[p], lr=lr, base_lr=lr, name=n, calib=id(p) in calib_ids, sliced=key in ("bW1", "bb1", "bW2", "bb2")))
    return torch.optim.Adam(groups, betas=(0.9, 0.99))


@torch.no_grad()
def predict(model, seeds, idx, n_shots, seed, B=4, per_route=False):
    bank = model.draw_bank(n_shots, torch.Generator().manual_seed(seed))
    S, M, cons, RS = [], [], [], None
    for i in range(0, seeds.shape[0], B):
        o = model(seeds[i:i + B], idx[i:i + B], bank, use_ckpt=False, per_route=per_route)
        S.append(o["spec"].float().cpu()); M.append(o["map"].float().cpu())
        if "cons" in o:
            cons.append(o["cons"].float().cpu() * (min(i + B, seeds.shape[0]) - i))
        if per_route and "route_stats" in o:
            if RS is None:
                RS = [([], []) for _ in o["route_stats"]]
            for r, (sp, mp) in enumerate(o["route_stats"]):
                RS[r][0].append(sp.float().cpu()); RS[r][1].append(mp.float().cpu())
    res = dict(spec=torch.cat(S).numpy(), map=torch.cat(M).numpy())
    if cons:
        res["cons"] = (torch.stack(cons).sum(0) / seeds.shape[0]).numpy()
    if RS is not None:
        res["routes"] = [(torch.cat(a).numpy(), torch.cat(b).numpy()) for a, b in RS]
    return res


def val_rmse(model, va, n_shots=EVAL_SHOTS, seed=999, B=7):
    p = predict(model, va["seeds"], va["idx"], n_shots, seed, B)
    vs = float(np.sqrt(((p["spec"] - va["spec"].cpu().numpy()) ** 2).mean()))
    vm = float(np.sqrt(((p["map"] - va["map"].cpu().numpy()) ** 2).mean()))
    return vs, vm, p.get("cons")


@torch.no_grad()
def fit_scale(model, tr, n=64, n_shots=128):
    """Closed-form global spectral scale + background on n training cases (as v1's nominal start)."""
    base = model.base
    base.bg.zero_()
    S = n_shots * 2 ** model.n_split
    p = predict(model, tr["seeds"][:n], tr["idx"][:n], S, 7, B=8)
    X = torch.tensor(p["spec"]).double().reshape(-1); Y = tr["spec"][:n].cpu().double().reshape(-1)
    Am = torch.stack([X, torch.ones_like(X)], 1)
    sol = torch.linalg.lstsq(Am, Y[:, None]).solution.ravel()
    a, b = float(sol[0]), float(sol[1])
    if a <= 0:
        a, b = float((X * Y).sum() / (X * X).sum()), 0.0
    base.log_scale += math.log(a); base.bg.fill_(b)


@torch.no_grad()
def chaos(model, va, n_cases=8, shots=16, rel=1e-4, seed=0):
    """Final log-growth of a 1e-4 input perturbation (MI band) for the combined output and per route."""
    base = model.base; N = model.cfg.N
    S = shots * 2 ** model.n_split
    bank = model.draw_bank(S, torch.Generator().manual_seed(seed))
    seeds, idx = va["seeds"][:n_cases], va["idx"][:n_cases]
    zeta = bank["xi"][:shots, N].imag * math.sqrt(2.0)
    A0 = base.input_field(seeds, bank["xi"][:shots, :N], zeta)
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    d = torch.complex(torch.randn(A0.shape, generator=g, device=DEV), torch.randn(A0.shape, generator=g, device=DEV))
    d = d / d.abs().pow(2).sum(-1, keepdim=True).sqrt() * rel * A0.abs().pow(2).sum(-1, keepdim=True).sqrt()
    o0 = model(seeds, idx, bank, use_ckpt=False, A0=A0, fields_only=True)
    o1 = model(seeds, idx, bank, use_ckpt=False, A0=A0 + d, fields_only=True)
    b = base.band_idx
    d0 = d.index_select(-1, b).abs().pow(2).sum(-1).sqrt().repeat(1, 2 ** model.n_split)
    f = lambda x, y: float(torch.log((x - y).index_select(-1, b).abs().pow(2).sum(-1).sqrt() / d0).mean())
    return dict(out=f(o1["Aout"], o0["Aout"]), routes=[f(u1, u0) for u1, u0 in zip(o1["states"], o0["states"])])


def del_profiles(model, va, n_cases=10, shots=16):
    """Per-route relative DEL residual vs z (per node) with the learned effective Lagrangian, and
    with the plain midpoint Lagrangian (dL = 0) for comparison."""
    base = model.base
    bank = model.draw_bank(shots * 2 ** model.n_split, torch.Generator().manual_seed(12))
    with torch.no_grad():
        o = model(va["seeds"][:n_cases], va["idx"][:n_cases], bank, n_traj=shots, use_ckpt=False, fields_only=True)
    out = []
    for r, rt in enumerate(model.routes):
        h = torch.full((rt.K,), rt.dz, dtype=base.rdtype, device=DEV)
        Keff, gref = o["ops"][r]["Keff"].detach(), o["ops"][r]["gref"].detach()
        rec = dict(K=rt.K, dz_m=rt.dz * 1000)
        for tag, Kz, gz in (("eff", Keff + rt.dl_curve(base).detach()[None], gref * (1 + rt.dl_d.detach())), ("plain", Keff, gref)):
            with torch.enable_grad():
                if model.n_split:
                    prof, tot, nn_ = [], 0.0, 0
                    for U, k0 in o["pieces"]:
                        n = U.shape[0] - 1
                        if n < 2:
                            prof += [float("nan")] * max(n, 0); continue
                        t, p = C4.del_general(U.detach(), h[k0:k0 + n], Kz[k0:k0 + n], gz[k0:k0 + n], o["pd"], base.band_idx, per_layer=True)
                        prof += p.detach().cpu().numpy().tolist() + [float("nan")]
                        tot += (n - 1) * float(t); nn_ += n - 1
                    rec[tag] = dict(rel=prof[:rt.K - 1], total=tot / max(nn_, 1))
                else:
                    t, p = C4.del_general(o["U"][r].detach(), h, Kz, gz, o["pd"], base.band_idx, per_layer=True)
                    rec[tag] = dict(rel=p.detach().cpu().numpy().tolist(), total=float(t))
        rec["z_m"] = [(k + 1) * rt.dz * 1000 for k in range(rt.K - 1)]
        out.append(rec)
    return out


def describe(model):
    """Learned multi-route quantities for the report."""
    d = {}
    with torch.no_grad():
        base = model.base
        d["learned"] = {k: v for k, v in base.summary().items() if isinstance(v, float)}
        if model.R > 1:
            d["region_nm"] = model.region_nm
            d["route_weights"] = model.region_weights().cpu().numpy().tolist()             # (R, 8)
            g = model.gates()
            d["gates"] = g.cpu().numpy().tolist() if g is not None else None               # (R, 20)
            d["sync_z_m"] = [(s + 1) * model.cfg.L / N_SYNC * 1000 for s in range(N_SYNC)]
            fb = (base.Om / (2 * math.pi)).index_select(0, base.band_idx).cpu().numpy()
            d["dl"] = [dict(K=rt.K, h_m=rt.dz * 1000, delta=float(rt.dl_d), c_rms_rad_per_km=float((rt.dl_scale * (rt.Bdl @ rt.dl_c)).pow(2).mean().sqrt()),
                            c_curve=(rt.dl_scale * (rt.Bdl @ rt.dl_c)).cpu().numpy().tolist(), dl_c=rt.dl_c.cpu().numpy().tolist()) for rt in model.routes]
            d["dl_freq_thz"] = fb.tolist()
        if model.n_split:
            d["split_bounds"] = model.split_bounds
            d["split_z_m"] = [b * model.cfg.L / model.Ks[0] * 1000 for b in model.split_bounds]
            d["kick_db"] = model.kick_db.cpu().numpy().tolist()
        d["psets"] = [dict(K=ps.K, gamma_corr=ps.gamma_corr.cpu().numpy().tolist(), disp_corr_rms=float(ps.disp_corr.pow(2).mean().sqrt()),
                           c_w_rms=float((ps.c_wr ** 2 + ps.c_wi ** 2).mean().sqrt()), c_rho_rms=float(ps.c_rho.pow(2).mean().sqrt())) for ps in model.psets]
    return d


def load_split_bounds(path=None):
    path = path or os.path.join(V5, "surprise_a.json")
    return list(json.load(open(path, encoding="utf-8"))["split_bounds"])


def build(arm, D, split_bounds=None, noise_init="v2"):
    sb = ()
    if ARMS[arm].get("split"):
        sb = split_bounds if split_bounds is not None else load_split_bounds()
    return MRModel(D.ds.wl, arm, sb, DEV, noise_init)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--B", type=int, default=4); ap.add_argument("--shots", type=int, default=256)
    ap.add_argument("--train", default="train"); ap.add_argument("--kappa", type=float, default=0.1)
    ap.add_argument("--warm", type=int, default=300); ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="code test: 4 val cases, 8 eval shots")
    ap.add_argument("--split-bounds", default="", help="arm c: override, e.g. 55,70")
    ap.add_argument("--cons-mode", default="shot", choices=["shot", "mean"])
    ap.add_argument("--anchor", type=float, default=0.0, help="extra: weight of a data loss on the fine route's own output")
    ap.add_argument("--noise-init", default="v2", choices=["v2", "flat"], help="v2: level and shape v2 started from (v1 A state); flat: -60 dB")
    ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing (40% slower; off: a 4.5 GB, three routes 11 GB)")
    a = ap.parse_args()
    global EVAL_SHOTS, FINAL_SHOTS
    if a.smoke:
        EVAL_SHOTS, FINAL_SHOTS = 8, 8
    out = os.path.join(V5, "runs", a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already finished"); return
    log = Logger(os.path.join(out, "log.txt"))
    torch.manual_seed(a.seed)
    D = C.V5Data()
    tr = D.torch(a.train); va = D.torch("val_nb")
    if a.smoke:
        va = {k: v[:4] for k, v in va.items()}
    sb = [int(x) for x in a.split_bounds.split(",") if x] or None
    model = build(a.arm, D, sb, a.noise_init)
    model.cons_mode = a.cons_mode
    S_train = a.shots * (2 if a.arm == "c" else 1)       # arm c: 128 -> 512 (a.shots = 256 is the common per-case budget)
    opt = make_opt(model)
    gen = torch.Generator().manual_seed(a.seed + 100)
    state = dict(step=0, elapsed=0.0, hist=[], gn=[], best=float("inf"), best_step=-1, last_ck=0.0, skipped=0, t_step=[])
    ck_path, best_path = os.path.join(CK5, f"{a.name}.pt"), os.path.join(CK5, f"{a.name}_best.pt")

    def save(path):
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state, gen=gen.get_state(), args=vars(a),
                         split_bounds=model.split_bounds), path)

    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; gen.set_state(ck["gen"].cpu())
        log(f"[{a.name}] RESUMED at step {state['step']} ({state['elapsed'] / 60:.1f} min)")
    else:
        fit_scale(model, tr)
        npar = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"[{a.name}] {vars(a)} | arm {a.arm} routes {model.Ks} sub-steps {[len(rt.sub_k) for rt in model.routes]} shared {model.shared} "
            f"gates {model.gates_on} no_dl {model.no_dl} split {model.split_bounds} | train shots {S_train} | params {npar} | gP0_ref {GP0_REF:.2f} "
            f"| log_scale {model.base.log_scale.item():.3f} bg {model.base.bg.item():.4f}")
        C.jdump(dict(args=vars(a), cfg=base_cfg(), gP0_ref=GP0_REF, arm=ARMS[a.arm], split_bounds=model.split_bounds, n_params=npar,
                     lr_new=LR_NEW, w_dl=W_DL, w_tie=W_TIE, lam_del=LAM_DEL), os.path.join(out, "config.json"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if not state["hist"]:
        vs, vm, _ = val_rmse(model, va)
        state["hist"].append(dict(step=0, val_spec=vs, val_map=vm))
        log(f"[{a.name}] step 0 | VAL spec {vs:.4f} map {vm:.4f}")
    t0 = time.time() - state["elapsed"]
    params = [p for g in opt.param_groups for p in g["params"]]
    run = dict(s=0.0, mp=0.0, d=0.0, c=0.0, n=0)
    bank = None
    n_tr = tr["seeds"].shape[0]
    while state["step"] < a.steps:
        ts = time.time()
        frac = state["step"] / a.steps
        mult = 1.0 if frac < 0.7 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.7) / 0.3))
        warm = state["step"] < a.warm
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult if (g["calib"] or not warm) else 0.0
        if bank is None or state["step"] % 200 == 0:
            bank = model.draw_bank(S_train, gen)
        bi = torch.randint(0, n_tr, (a.B,), generator=gen).to(DEV)
        o = model(tr["seeds"][bi], tr["idx"][bi], bank, n_traj=16, use_ckpt=a.ckpt, want_r1=a.anchor > 0)
        ls, lm = rmse(o["spec"], tr["spec"][bi]), rmse(o["map"], tr["map"][bi])
        dels = model.del_terms(o)
        dl = sum(dels)
        loss = ls + lm + sum(model.penalties().values()) + LAM_DEL * dl
        if a.anchor > 0 and "r1_stats" in o:                 # extra: the fine route alone must also fit the data
            loss = loss + a.anchor * (rmse(o["r1_stats"][0], tr["spec"][bi]) + rmse(o["r1_stats"][1], tr["map"][bi]))
        lc = o["cons"].mean(0).sum() if "cons" in o else None
        if lc is not None:
            loss = loss + a.kappa * lc
        opt.zero_grad(set_to_none=True)
        ok = bool(torch.isfinite(loss)); sq = 0.0
        if ok:
            loss.backward()
            for g in opt.param_groups:
                p = g["params"][0]
                if p.grad is None:
                    continue
                if g["lr"] == 0.0:
                    p.grad = None; continue
                if g.get("sliced"):                          # stacked branch tensors: clip each layer's slice, as the per-layer tensors of arm (a)
                    nl = p.grad.flatten(1).norm(dim=1)
                    if not bool(torch.isfinite(nl).all()):
                        ok = False; break
                    sq += float((nl ** 2).sum())
                    p.grad.mul_((CLIP / nl.clamp_min(1e-30)).clamp(max=1.0).view(-1, *([1] * (p.grad.ndim - 1))))
                    continue
                n_ = p.grad.norm()
                if not torch.isfinite(n_):
                    ok = False; break
                sq += float(n_) ** 2
                if n_ > CLIP:
                    p.grad.mul_(CLIP / n_)
        if ok:
            opt.step()
            run["s"] += ls.item(); run["mp"] += lm.item(); run["d"] += dl.item(); run["c"] += lc.item() if lc is not None else 0.0; run["n"] += 1
        else:
            opt.zero_grad(set_to_none=True); state["skipped"] += 1
        state["gn"].append([state["step"], math.sqrt(sq) if ok else float("nan"), ls.item(), lm.item()] + [x.item() for x in dels])
        state["step"] += 1
        state["t_step"].append(time.time() - ts)
        el = time.time() - t0; state["elapsed"] = el
        if state["step"] % a.eval_every == 0 or state["step"] >= a.steps:
            vs, vm, vc = val_rmse(model, va)
            tot = vs + vm; n = max(run["n"], 1)
            rec = dict(step=state["step"], t_min=el / 60, train_spec=run["s"] / n, train_map=run["mp"] / n, train_del=run["d"] / n, train_cons=run["c"] / n,
                       val_spec=vs, val_map=vm, gP0=float(model.base.gP0()), noise_db=float(model.base.noise_db), seed_db=float(model.base.seed_db),
                       pjit=float(model.base.pjit()), grad_norm=math.sqrt(sq), skipped=state["skipped"])
            with torch.no_grad():
                if model.R > 1:
                    rec["w"] = model.region_weights().cpu().numpy().round(4).tolist()
                    g = model.gates()
                    if g is not None:
                        rec["gate_mean"] = g.mean(1).cpu().numpy().round(4).tolist(); rec["gate_max"] = float(g.max())
                    rec["dl_d"] = [float(rt.dl_d) for rt in model.routes]
                    rec["val_cons"] = vc.mean(0).tolist() if vc is not None else None
                if model.n_split:
                    rec["kick_db"] = model.kick_db.cpu().numpy().tolist()
            state["hist"].append(rec); run = dict(s=0.0, mp=0.0, d=0.0, c=0.0, n=0)
            if math.isfinite(tot) and tot < state["best"] and state["step"] > a.warm:
                state["best"], state["best_step"] = tot, state["step"]; save(best_path)
            extra = ""
            if model.R > 1:
                extra = f" | cons {rec['train_cons']:.3e} w1 {np.mean(rec['w'][0]):.3f}" + (f" gate {np.mean(rec['gate_mean']):.4f}" if "gate_mean" in rec else "")
            if model.n_split:
                extra += f" | kick {rec['kick_db']}"
            log(f"[{a.name}] step {state['step']} t={el / 60:.1f}m ({np.mean(state['t_step'][-a.eval_every:]):.2f}s/step) | train spec {rec['train_spec']:.4f} "
                f"map {rec['train_map']:.4f} del {rec['train_del']:.2e} | VAL spec {vs:.4f} map {vm:.4f} | gP0 {rec['gP0']:.2f} noise {rec['noise_db']:.1f}dB "
                f"seed {rec['seed_db']:.1f}dB |g| {math.sqrt(sq):.2e} skip {state['skipped']}{extra}")
            C.jdump(state["hist"], os.path.join(out, "history.json"))
        if el - state["last_ck"] >= 600:
            state["last_ck"] = el; save(ck_path)
    save(ck_path)
    finalize(a, model, D, va, state, out, log)


def finalize(a, model, D, va, state, out, log):
    best_path = os.path.join(CK5, f"{a.name}_best.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEV, weights_only=False)["model"])
    model.eval()
    mean = D.train_mean(a.train)
    p = predict(model, va["seeds"], va["idx"], FINAL_SHOTS, 2024, B=4, per_route=True)
    tspec, tmap = va["spec"].cpu().numpy(), va["map"].cpu().numpy()
    met = C.summarize(C.per_case(p["spec"], p["map"], tspec, tmap, mean["spec"], mean["map"]))
    np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=p["spec"], val_map=p["map"])
    g = np.asarray(state["gn"], dtype=np.float64)
    np.save(os.path.join(out, "gradnorms.npy"), g)
    fin = dict(name=a.name, arm=a.arm, args=vars(a), steps=state["step"], best_step=state["best_step"], minutes=state["elapsed"] / 60,
               sec_per_step=float(np.median(state["t_step"])) if state["t_step"] else None, val_nb=met,
               grad=C.grad_stats(g[:, 1]) if len(g) else None, skipped=state["skipped"],
               peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None)
    if "routes" in p:
        fin["val_nb_routes"] = [C.summarize(C.per_case(sp, mp, tspec, tmap, mean["spec"], mean["map"])) for sp, mp in p["routes"]]
    if "cons" in p:
        fin["cons_vs_z"] = p["cons"].tolist()                                              # (20, R-1): pairs (R1,R3), (R2,R3)
    for key, fn in (("chaos", lambda: chaos(model, va)), ("del_profile", lambda: del_profiles(model, va)), ("describe", lambda: describe(model))):
        try:
            fin[key] = fn()
        except Exception as e:                                                             # never lose a finished run to a diagnostic
            fin[key + "_error"] = repr(e)
    C.jdump(fin, os.path.join(out, "final.json"))
    ch = fin.get("chaos", {}).get("out", float("nan"))
    log(f"[{a.name}] FINAL best step {state['best_step']}/{state['step']}: VAL(non-band) spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} "
        f"skill {met['map_skill']:.3f} valid {met['map_valid_frac']:.2f} | grad median {fin['grad']['median']:.3g} >1e3 "
        f"{100 * fin['grad']['frac_gt_1e3']:.1f}% | chaos {ch:.2f} | {fin['sec_per_step']:.2f} s/step | peak {fin['peak_mem_gb']} GB")


if __name__ == "__main__":
    main()
