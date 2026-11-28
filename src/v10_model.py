"""v10 physics model with routes on ARBITRARY layer boundaries, for the multi-resolution tests.

Every route ("GRoute") is a list of layer boundaries z_0 = 0 < ... < z_K = L with its own parameters
(dispersion / Kerr z-splines, per-layer log-filters and Kerr scale, per-layer branch networks from L/3 on,
learned effective Lagrangian).  Per-layer scale w_k = 154 dz_k / L (= the v5 ratio 154/K for uniform layers).
A route can be initialised from any v5-v9 route (uniform, stacked branches) by mapping over the overlap:
filters are summed over the covered source layers (log-filters compose by addition), Kerr scales averaged,
z-splines and the effective Lagrangian copied, and each branch layer copies the source branch layer with the
largest overlap (its weight w_k equals the summed weight of the source layers it replaces).

Modes (MRModelV10.v10["mode"]):
  single  one route.  Uniform N layers or regional resolution (n_low layers on [0, z_s], n_high on [z_s, L]).
  cfr     coarse first, fine as residual: per coarse segment k, from the same start state A_k,
            a_c = coarse step, a_f = fine sub-steps,  A_{k+1} = a_c + sum_b g(k,b) (a_f - a_c)_b  (MI band only,
            8 bands), rescaled to the energy of a_c.  gates "free": g = sigmoid(theta[k, b]);
            gates "surprise": g = sigmoid(alpha_b (log s(k,b) - m_b) + c_b), s = online local disagreement
            |a_f - a_c|^2 / |a_f|^2 in band b (per case, detached).
  adapt   adaptive sub-stepping: per coarse segment the 1-, 2- and 4-sub-step refinements from the same start
          state, mixed per band with softmax weights over online surprise features; cost = expected sub-steps.
Shared calibration, input field (sinc, one-sided ASE), trace-shift detector, learned response, fine drift:
inherited from MRModelV7 (v9 options).  Optional measurement capacity: detector branch (D1), per-acquisition
latents offset / jitter scale / gain (D2).
"""
import os, sys, math, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v4_common as C4
import v7_common as C7
import train_v5 as T
import train_v6 as T6
from v5_common import DEV, GP0_REF, GP0_PRIOR_SIGMA
from physics import bspline_basis

NBAND = 8
L_KM = None


def band_onehot(base, nb=NBAND):
    lam = base.lam_np[base.band_idx.cpu().numpy()]
    order = np.argsort(lam)
    groups = np.array_split(order, nb)
    Mg = np.zeros((nb, len(lam)))
    for b, g in enumerate(groups):
        Mg[b, g] = 1.0
    edges = [float(lam[g].min()) for g in groups] + [float(lam[groups[-1]].max())]
    return torch.as_tensor(Mg, dtype=base.rdtype, device=base.t.device), edges


class GRoute(nn.Module):
    def __init__(self, base, zb, nb, width_mult=1.0, n_dl=8):
        super().__init__()
        cfg = base.cfg
        zb = np.asarray(zb, dtype=np.float64)
        self.zb = zb; self.K = len(zb) - 1
        dz = np.diff(zb); zm = 0.5 * (zb[:-1] + zb[1:])
        dev, rd = base.t.device, base.rdtype
        buf = lambda n, a, dt=rd: self.register_buffer(n, torch.as_tensor(np.asarray(a), dtype=dt, device=dev), persistent=False)
        buf("dz", dz); buf("w", 154.0 * dz / cfg.L)
        buf("Bz", bspline_basis(zm, cfg.n_z_knots, 0.0, cfg.L)); buf("att", np.exp(-base.alpha * zm))
        M = cfg.c_taps
        self.disp_corr = nn.Parameter(torch.zeros(cfg.n_z_knots, 3, device=dev))
        self.gamma_corr = nn.Parameter(torch.zeros(cfg.n_z_knots, device=dev))
        self.c_wr = nn.Parameter(torch.zeros(self.K, 2 * M + 1, device=dev))
        self.c_wi = nn.Parameter(torch.zeros(self.K, 2 * M + 1, device=dev))
        self.c_rho = nn.Parameter(torch.zeros(self.K, device=dev))
        self.bl = [k for k in range(self.K) if zm[k] >= cfg.L * cfg.b_switch_frac]        # layers with a branch
        self.bmap = {k: j for j, k in enumerate(self.bl)}
        nl = len(self.bl)
        H = int(round(cfg.b_h1 * width_mult)); self.H = H
        self.bW1 = nn.Parameter(torch.zeros(max(nl, 1), nb, H, device=dev)); self.bb1 = nn.Parameter(torch.zeros(max(nl, 1), H, device=dev))
        self.bW2 = nn.Parameter(torch.zeros(max(nl, 1), H, 2 * nb, device=dev)); self.bb2 = nn.Parameter(torch.zeros(max(nl, 1), 2 * nb, device=dev))
        self.register_buffer("bmask", torch.zeros(max(nl, 1), H, device=dev))
        self.dl_c = nn.Parameter(torch.zeros(n_dl, device=dev)); self.dl_d = nn.Parameter(torch.zeros((), device=dev))
        fb = (base.Om / (2 * math.pi)).index_select(0, base.band_idx).cpu().numpy()
        buf("Bdl", bspline_basis(fb, n_dl, float(fb.min()), float(fb.max())))
        self.dl_scale = abs(cfg.beta2) / 2 * base.Om_ref ** 2

    # -------------------------------------------------------------- initialisation from a v5-v9 route
    @torch.no_grad()
    def init_from(self, ps, rt, L, width_extra_seed=0):
        Ks = ps.c_wr.shape[0]; dzs = L / Ks
        lo, hi = self.zb[:-1, None], self.zb[1:, None]
        plo = np.arange(Ks)[None, :] * dzs; phi = plo + dzs
        O = np.clip(np.minimum(hi, phi) - np.maximum(lo, plo), 0, None) / dzs          # (K, Ks)
        O[O < 1e-12] = 0.0
        Ot = torch.as_tensor(O, dtype=self.c_wr.dtype, device=self.c_wr.device)
        ws = 154.0 / Ks
        self.disp_corr.copy_(ps.disp_corr); self.gamma_corr.copy_(ps.gamma_corr)
        self.c_wr.copy_((Ot @ ps.c_wr) * (ws / self.w)[:, None]); self.c_wi.copy_((Ot @ ps.c_wi) * (ws / self.w)[:, None])
        self.c_rho.copy_((Ot @ ps.c_rho) / Ot.sum(1).clamp_min(1e-12))
        self.dl_c.copy_(rt.dl_c); self.dl_d.copy_(rt.dl_d)
        ksw = ps.k_switch
        src_mid = (np.arange(Ks) + 0.5) * dzs
        g = torch.Generator().manual_seed(1234 + width_extra_seed)
        for k in self.bl:
            cand = [i for i in np.nonzero(O[k])[0] if i >= ksw]
            if cand:
                i = max(cand, key=lambda i: O[k, i])
            else:
                i = ksw + int(np.argmin(np.abs(src_mid[ksw:] - 0.5 * (self.zb[k] + self.zb[k + 1]))))
            j, js = self.bmap[k], i - ksw
            h = int(ps.bmask[js].sum().item())
            self.bW1[j].zero_(); self.bb1[j].zero_(); self.bW2[j].zero_(); self.bb2[j].zero_()
            self.bW1[j, :, :h] = ps.bW1[js, :, :h]; self.bb1[j, :h] = ps.bb1[js, :h]
            self.bW2[j, :h] = ps.bW2[js, :h]; self.bb2[j] = ps.bb2[js]
            self.bmask[j, :h] = 1.0
            if self.H > h:                                                              # widened branch: new units start with random input weights, zero output
                bound = 1.0 / math.sqrt(self.bW1.shape[1])
                self.bW1[j, :, h:] = ((torch.rand(self.bW1.shape[1], self.H - h, generator=g) * 2 - 1) * bound).to(self.bW1.device)
                self.bmask[j, h:] = 1.0

    def n_params(self):
        n = sum(p.numel() for n_, p in self.named_parameters() if not n_.startswith("b"))
        m = self.bmask[:len(self.bl)]
        nb = self.bW1.shape[1]
        for j in range(len(self.bl)):
            h = int(m[j].sum().item())
            n += nb * h + h + h * 2 * nb + 2 * nb
        return int(n)

    # -------------------------------------------------------------- operators and one Strang layer
    def ops(self, model, pd):
        base = model.base
        Keff = base.Knom[None, :] + (self.Bz @ self.disp_corr) @ base.disp_basis          # (K, N)
        cr = self.w[:, None] * (self.c_wr @ model.fir_cos - self.c_wi @ model.fir_sin)
        ci = self.w[:, None] * (self.c_wr @ model.fir_sin + self.c_wi @ model.fir_cos)
        logH = torch.complex(cr, Keff * self.dz[:, None] + ci)
        gfac = 1 + self.Bz @ self.gamma_corr
        g = base.gP0() * self.att * gfac * torch.exp(self.c_rho)
        gref = GP0_REF * self.att * gfac
        return dict(Keff=Keff, gref=gref, Hh=torch.exp(0.5 * logH), gdz=(g * self.dz)[None, :] * pd[:, None], cr=cr, ci=ci, pd=pd)

    def layer(self, model, Af, k, o, stats=None):
        base = model.base
        h = o["Hh"][k]
        Af = Af * h
        A = torch.fft.ifft(Af, norm="ortho")
        A = A * torch.exp(1j * o["gdz"][:, k, None, None] * (A.real ** 2 + A.imag ** 2))
        Af = torch.fft.fft(A, norm="ortho")
        if k in self.bmap:
            j = self.bmap[k]
            Ab = Af.index_select(-1, base.band_idx)
            x = F.layer_norm(torch.log(Ab.real ** 2 + Ab.imag ** 2 + 1e-8), (base.nb,))
            hd = F.gelu(x @ self.bW1[j] + self.bb1[j]) * self.bmask[j]
            a_, b_ = (hd @ self.bW2[j] + self.bb2[j]).chunk(2, -1)
            lf = self.w[k] * torch.complex(model.cfg.b_amp * torch.tanh(a_), b_)
            if stats is not None:
                stats.append((k, (lf.real ** 2 + lf.imag ** 2).mean()))
            Af = Af.index_copy(-1, base.band_idx, Ab * torch.exp(lf))
        return Af * h

    def penalty(self):
        p = 1e-2 * (self.disp_corr ** 2).mean() + 1e-2 * (self.gamma_corr ** 2).mean()
        p = p + 1e-2 * ((self.c_wr ** 2).mean() + (self.c_wi ** 2).mean()) + 1e-2 * (self.c_rho ** 2).mean()
        return p + 1e-6 * sum((q ** 2).sum() for q in (self.bW1, self.bb1, self.bW2, self.bb2))

    def dl_curve(self, base):
        c = base.Knom.new_zeros(base.cfg.N)
        return c.index_copy(0, base.band_idx, self.dl_scale * (self.Bdl @ self.dl_c))

    def del_res(self, model, U, o, k0=0):
        n = U.shape[0] - 1
        if n < 2:
            return None
        base = model.base
        Kz = (o["Keff"] + self.dl_curve(base)[None, :])[k0:k0 + n]
        gz = (o["gref"] * (1 + self.dl_d))[k0:k0 + n]
        return C4.del_general(U, self.dz[k0:k0 + n], Kz, gz, o["pd"], base.band_idx)

    def flops_layer(self, k, N, nb):
        f = 10 * N * math.log2(N) + 12 * N
        if k in self.bmap:
            h = int(self.bmask[self.bmap[k]].sum().item())
            f += 2 * (nb * h + h * 2 * nb) + 12 * nb
        return f


def uniform(L, n):
    return np.linspace(0.0, L, n + 1)


def regional(L, zs, n_low, n_high):
    return np.concatenate([np.linspace(0.0, zs, n_low + 1), np.linspace(zs, L, n_high + 1)[1:]])


def refine(zc, m):
    """Split every coarse segment into m[k] equal sub-layers (m int or list)."""
    m = [m] * (len(zc) - 1) if np.isscalar(m) else list(m)
    out = [zc[0]]
    for k in range(len(zc) - 1):
        out += list(np.linspace(zc[k], zc[k + 1], m[k] + 1)[1:])
    return np.array(out), m


class MRModelV10(C7.MRModelV7):
    """Built from a trained MRModelV7 (v9 options); the old three routes are replaced by v10 routes."""

    def setup_v10(self, spec, src_route=0):
        """spec: dict(mode, zb | coarse & fine, gates, width_mult, detbranch, latent ...)."""
        base, cfg = self.base, self.cfg
        L = cfg.L
        self.v10 = dict(spec)
        ps, rt = self.psets[src_route], self.routes[src_route]
        wm = spec.get("width_mult", 1.0)
        mode = spec["mode"]
        mk = lambda zb, s=0: (lambda r: (r.init_from(ps, rt, L, s), r)[1])(GRoute(base, zb, base.nb, wm))
        if mode == "single":
            self.groutes = nn.ModuleList([mk(spec["zb"])])
        elif mode == "ens":                                                              # ensemble control: 3 routes, same layers, mapped from J_s0's R1 / R2 / R3, shots pooled
            rs = []
            for i in range(3):
                r_ = GRoute(base, spec["zb"], base.nb, wm); r_.init_from(self.psets[i], self.routes[i], L, i); rs.append(r_)
            self.groutes = nn.ModuleList(rs)
        elif mode == "cfr":
            zc = uniform(L, spec["coarse"]) if "zc" not in spec else np.asarray(spec["zc"])
            zf, mlist = refine(zc, spec["fine"])
            self.v10["m"] = mlist
            self.groutes = nn.ModuleList([mk(zc), mk(zf, 1)])
            self.fstart = np.concatenate([[0], np.cumsum(mlist)])
        elif mode == "adapt":
            zc = uniform(L, spec["coarse"])
            opts = spec.get("opts", [1, 2, 4])
            self.v10["opts"] = opts
            rs = [mk(zc)] + [mk(refine(zc, m)[0], i + 1) for i, m in enumerate(opts[1:])]
            self.groutes = nn.ModuleList(rs)
        else:
            raise ValueError(mode)
        # drop the old routes
        for n in ("psets", "routes"):
            delattr(self, n)
        for n in ("gate_theta", "out_logits", "pool_logits"):
            if hasattr(self, n):
                delattr(self, n)
        self.joint = False
        Mg, edges = band_onehot(base)
        self.register_buffer("Mg", Mg, persistent=False); self.band_edges = edges
        Kc = self.groutes[0].K
        dev = base.t.device
        if mode == "cfr":
            g0 = spec.get("gate_init", 0.1)
            if spec.get("gates", "free") == "free":
                gi = np.full(Kc, g0)
                if spec.get("gate_init_high") is not None:                                   # bias: fine route starts open after (or before) the split
                    zmid = 0.5 * (self.groutes[0].zb[:-1] + self.groutes[0].zb[1:])
                    late = zmid > spec["gate_split"]
                    gi[late if spec.get("gate_high_side", "late") == "late" else ~late] = spec["gate_init_high"]
                th = torch.as_tensor(np.log(gi / (1 - gi)), dtype=torch.float32, device=dev)[:, None].expand(Kc, NBAND).clone()
                self.cfr_theta = nn.Parameter(th)
            else:
                self.cfr_alpha = nn.Parameter(torch.full((NBAND,), 1.0, device=dev))
                self.cfr_c = nn.Parameter(torch.full((NBAND,), math.log(g0 / (1 - g0)), device=dev))
                self.register_buffer("cfr_m", torch.zeros(NBAND, device=dev)); self.register_buffer("cfr_m_set", torch.zeros((), device=dev))
        if mode == "ens":
            self.ens_logits = nn.Parameter(torch.zeros(3, device=dev))
        if spec.get("pool2"):
            self.pool2_logits = nn.Parameter(torch.tensor([2.0, 0.0], device=dev))
        if mode == "adapt":
            no = len(self.v10["opts"])
            self.ad_c = nn.Parameter(torch.full((no - 1, NBAND), -2.0, device=dev))
            self.ad_beta = nn.Parameter(torch.tensor([0.5 * (i + 1) for i in range(no - 1)], device=dev))
            self.register_buffer("ad_m", torch.zeros(NBAND, device=dev)); self.register_buffer("ad_m_set", torch.zeros((), device=dev))
        add_measurement(self, spec)
        self.to(dev)

    # -------------------------------------------------------------- latents (D2)
    def encode(self, spec_meas, sample=True):
        mu, lv = self.lat_enc(spec_meas).chunk(2, -1)
        lv = lv.clamp(-8, 2)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if sample else mu
        kl = 0.5 * (mu ** 2 + torch.exp(lv) - lv - 1).sum(-1).mean()
        return z * self.lat_sd, kl, mu

    _detect = None   # set below (detect_ext)

    # -------------------------------------------------------------- propagation
    def _band_mix(self, a, d, wb):
        """a + d inside the MI band with per-bin weights wb (B or 1, nb); energy rescaled to a's."""
        band = self.base.band_idx
        y = a.index_copy(-1, band, a.index_select(-1, band) + wb[:, None, :].to(a.real.dtype) * d.index_select(-1, band))
        return y * torch.sqrt((a.abs() ** 2).sum(-1, keepdim=True) / (y.abs() ** 2).sum(-1, keepdim=True).clamp_min(1e-30))

    def _bandsurprise(self, ref, d):
        band = self.base.band_idx
        pr = ref.index_select(-1, band).abs() ** 2; pd_ = d.index_select(-1, band).abs() ** 2
        return torch.log(((pd_ @ self.Mg.T) / (pr @ self.Mg.T).clamp_min(1e-30)).mean(1).clamp_min(1e-12)).detach()   # (B, 8)

    def propagate(self, A0, pd, n_traj=0, want_stats=False):
        mode = self.v10["mode"]
        R = self.groutes
        ops = [r.ops(self, pd) for r in R]
        stats = [] if want_stats else None
        out = dict(ops=ops, dels=[], budget=A0.real.new_zeros(()), fine_l2=A0.real.new_zeros(()))
        nt = n_traj
        if mode == "ens":
            outs = []
            for ri, r in enumerate(R):
                x = A0; U = [x[:, :nt]] if nt else None
                for k in range(r.K):
                    x = r.layer(self, x, k, ops[ri], stats if ri == 0 else None)
                    if nt:
                        U.append(x[:, :nt])
                outs.append(x)
                if nt:
                    d = r.del_res(self, torch.stack(U, 0), ops[ri])
                    if d is not None:
                        out["dels"].append(d / 3)
            out["Aout"] = outs[0]; out["pool_states"] = outs; out["pool_w"] = "ens"
        if mode == "single":
            r, o = R[0], ops[0]
            x = A0; U = [x[:, :nt]] if nt else None
            for k in range(r.K):
                x = r.layer(self, x, k, o, stats)
                if nt:
                    U.append(x[:, :nt])
            out["Aout"] = x
            if nt:
                d = r.del_res(self, torch.stack(U, 0), o)
                if d is not None:
                    out["dels"].append(d)
        elif mode == "cfr":
            G, Fr = R[0], R[1]; oG, oF = ops
            fst = []
            x = A0; Uc = [x[:, :nt]] if nt else None
            gates, surp = [], []
            if self.v10.get("gates", "free") == "free":
                gfree = torch.sigmoid(self.cfr_theta)
            for k in range(G.K):
                ac = G.layer(self, x, k, oG, None)
                y = x; Uf = [y[:, :nt]] if nt else None
                for j in range(self.fstart[k], self.fstart[k + 1]):
                    y = Fr.layer(self, y, j, oF, fst)
                    if nt:
                        Uf.append(y[:, :nt])
                d = y - ac
                s = self._bandsurprise(y, d)                                               # (B, 8) log local disagreement
                surp.append(s)
                if self.v10.get("gates", "free") == "free":
                    g = gfree[k][None].expand(x.shape[0], -1)
                else:
                    if self.training and not bool(self.cfr_m_set):
                        with torch.no_grad():
                            self.cfr_m.copy_(s.mean(0)); self.cfr_m_set.fill_(1.0)
                    g = torch.sigmoid(self.cfr_alpha * (s - self.cfr_m) + self.cfr_c)
                gates.append(g)
                x = self._band_mix(ac, d, g @ self.Mg)
                if nt:
                    Uc.append(x[:, :nt])
                    dd = Fr.del_res(self, torch.stack(Uf, 0), oF, k0=int(self.fstart[k]))
                    if dd is not None:
                        out["dels"].append(dd / G.K)
            out["Aout"] = x
            if self.v10.get("pool2"):                                                       # agent addition: pool with the coarse-only trajectory
                xc = A0
                for k in range(G.K):
                    xc = G.layer(self, xc, k, oG, None)
                out["pool_states"] = [x, xc]
            out["gates"] = torch.stack(gates, 1)                                           # (B, Kc, 8)
            out["surprise"] = torch.stack(surp, 1)
            out["budget"] = out["gates"].mean()
            if fst:
                out["fine_l2"] = torch.stack([v for _, v in fst]).mean()
            if nt:
                d = G.del_res(self, torch.stack(Uc, 0), oG)
                if d is not None:
                    out["dels"].append(d)
        elif mode == "adapt":
            G = R[0]; opts = self.v10["opts"]
            x = A0; Uc = [x[:, :nt]] if nt else None
            pis, surp = [], []
            fst = []
            for k in range(G.K):
                a1 = G.layer(self, x, k, ops[0], None)
                res = [a1]
                for i, m in enumerate(opts[1:]):
                    y = x; Uf = [y[:, :nt]] if nt else None
                    for j in range(k * m, (k + 1) * m):
                        y = R[i + 1].layer(self, y, j, ops[i + 1], fst)
                        if nt:
                            Uf.append(y[:, :nt])
                    res.append(y)
                    if nt:
                        dd = R[i + 1].del_res(self, torch.stack(Uf, 0), ops[i + 1], k0=k * m)
                        if dd is not None:
                            out["dels"].append(dd / (G.K * (len(opts) - 1)))
                s = self._bandsurprise(res[-1], res[-1] - a1)
                surp.append(s)
                if self.training and not bool(self.ad_m_set):
                    with torch.no_grad():
                        self.ad_m.copy_(s.mean(0)); self.ad_m_set.fill_(1.0)
                zf = (s - self.ad_m)[:, None, :]                                           # (B, 1, 8)
                logits = torch.cat([torch.zeros_like(zf), self.ad_beta[None, :, None] * zf + self.ad_c[None]], 1)   # (B, no, 8)
                pi = torch.softmax(logits, 1)
                pis.append(pi)
                band = self.base.band_idx
                yb = a1.index_select(-1, band)
                for i in range(1, len(opts)):
                    yb = yb + (pi[:, i] @ self.Mg)[:, None, :].to(a1.real.dtype) * (res[i] - a1).index_select(-1, band)
                y = a1.index_copy(-1, band, yb)
                x = y * torch.sqrt((a1.abs() ** 2).sum(-1, keepdim=True) / (y.abs() ** 2).sum(-1, keepdim=True).clamp_min(1e-30))
                if nt:
                    Uc.append(x[:, :nt])
            out["Aout"] = x
            P_ = torch.stack(pis, 1)                                                       # (B, Kc, no, 8)
            out["pi"] = P_
            out["surprise"] = torch.stack(surp, 1)
            msteps = torch.tensor(opts, dtype=P_.dtype, device=P_.device)
            out["exp_steps"] = (P_ * msteps[None, None, :, None]).sum(2)                   # (B, Kc, 8)
            out["budget"] = (out["exp_steps"].mean() - 1) / (opts[-1] - 1)
            if fst:
                out["fine_l2"] = torch.stack([v for _, v in fst]).mean()
            if nt:
                d = G.del_res(self, torch.stack(Uc, 0), ops[0])
                if d is not None:
                    out["dels"].append(d)
        if want_stats:
            out["branch_stats"] = stats
        return out

    def forward(self, seeds, idx, bank, z=None, n_traj=0, use_ckpt=False, want_stats=False, **kw):
        self._line = bank.get("line") if self.line_on else None
        self._z = None
        self._lat = z
        try:
            base, N = self.base, self.cfg.N
            xi = bank["xi"]
            pd = base.pump_drift(idx)
            A0 = base.input_field(seeds, xi[:, :N], xi[:, N].imag * math.sqrt(2.0))
            out = self.propagate(A0, pd, n_traj, want_stats)
            if "pool_states" in out:
                lg = self.ens_logits if out.get("pool_w") == "ens" else self.pool2_logits
                mean, rmap = T6.pooled_stats([self._detect(u, idx, xi) for u in out["pool_states"]], torch.softmax(lg, 0))
            else:
                mean, rmap = T.shot_stats(self._detect(out["Aout"], idx, xi))
            out["spec"], out["map"], out["pd"] = mean + base.bg, rmap, pd
            out["cons"] = mean.new_zeros(1, 1)
            if hasattr(self, "db1"):
                out["db_l2"] = self._db_l2
            return out
        finally:
            self._line, self._z, self._lat = None, None, None

    # -------------------------------------------------------------- losses
    def del_terms(self, o):
        return o["dels"]

    def penalties(self):
        p = dict(self.base.correction_penalty())
        p["routes"] = sum(r.penalty() for r in self.groutes)
        if len(self.groutes) > 1:
            dm = torch.stack([r.disp_corr for r in self.groutes]); gm = torch.stack([r.gamma_corr for r in self.groutes])
            p["tie"] = T.W_TIE * (((dm - dm.mean(0, keepdim=True)) ** 2).mean() + ((gm - gm.mean(0, keepdim=True)) ** 2).mean()) * len(self.groutes)
        p["dl"] = T.W_DL * sum((r.dl_c ** 2).mean() + r.dl_d ** 2 for r in self.groutes)
        p["gP0_ref"] = 1e-2 * ((self.base.log_gP0 - math.log(GP0_REF)) / GP0_PRIOR_SIGMA) ** 2
        return p

    # -------------------------------------------------------------- bookkeeping
    def n_params(self):
        n = sum(r.n_params() for r in self.groutes)
        rid = {id(p) for r in self.groutes for p in r.parameters()}
        n += sum(p.numel() for p in self.parameters() if id(p) not in rid)
        return int(n)

    def flops_per_case(self, shots=1024):
        N, nb, P = self.cfg.N, self.base.nb, self.base.det_lam.shape[0]
        f = 0.0
        for r in self.groutes:
            f += sum(r.flops_layer(k, N, nb) for k in range(r.K))
        mode = self.v10["mode"]
        if mode in ("cfr", "adapt"):
            f += self.groutes[0].K * (len(self.groutes) - 1) * (8 * nb + 4 * N)
        npool = 3 if mode == "ens" else (2 if self.v10.get("pool2") else 1)
        if self.v10.get("pool2"):
            f += sum(self.groutes[0].flops_layer(k, N, nb) for k in range(self.groutes[0].K))
        f += npool * (2 * N * P + 30 * P)
        if hasattr(self, "db1"):
            f += npool * 2 * (P * 32 + 32 * P)
        return float(shots * f + npool * 2 * P * P * shots)


def detect_ext(self, Af, idx, xi):
    z = self._lat
    if z is None and not hasattr(self, "db1"):
        return C7.MRModelV7._detect(self, Af, idx, xi)
    base, N = self.base, self.cfg.N
    P = base.det_lam.shape[0]
    sc = base.gain(idx) * math.exp(-base.alpha * self.cfg.L)
    if getattr(self, "fine_g", None) is not None:
        sc = sc * torch.exp(self._bfine(idx) @ self.fine_g).to(sc.dtype)
    if z is not None:
        sc = sc * (1 + z[:, 2]).to(sc.dtype)
    S = base.detect(Af) * sc[:, None, None]
    js = self.jitter_sigmas()
    e1 = (xi[:, N + 1].imag * math.sqrt(2.0)).to(S.dtype); e2 = (xi[:, N + 2].imag * math.sqrt(2.0)).to(S.dtype)
    pos = torch.arange(P, device=S.device, dtype=S.dtype)
    far = (P - 1 - pos) / (P - 1)
    d = (js[0] * e1[:, None] + js[1] * e2[:, None] * far[None])[None]                  # (1, M, P)
    if z is not None:
        d = d * (1 + z[:, 1])[:, None, None] + z[:, 0][:, None, None]                   # (B, M, P)
    if getattr(self, "jit_u", None) is not None:
        u = 0.5 * torch.erf((xi[:, N + 3].imag * math.sqrt(2.0)).to(S.dtype) / math.sqrt(2.0))
        d = d + torch.exp(self.jit_u) * u[None, :, None]
    x = (pos[None, None] + d).clamp(0, P - 1).expand(S.shape[0], -1, -1)
    i0 = x.detach().floor().clamp(max=P - 2).long(); f = x - i0
    S = torch.gather(S, 2, i0) * (1 - f) + torch.gather(S, 2, i0 + 1) * f
    if getattr(self, "det_k", None) is not None:
        k = self.det_k.clone(); k[4] = k[4] + 1.0; k = (k / k.sum()).to(S.dtype)
        Sp = F.pad(S.reshape(-1, 1, P), (4, 4), mode="replicate")
        S = F.conv1d(Sp, k.view(1, 1, 9)).view(S.shape)
    if hasattr(self, "db1"):
        xin = torch.log(S.clamp_min(1e-6)); xin = xin - xin.mean(-1, keepdim=True)
        corr = 0.1 * torch.tanh(self.db2(F.gelu(self.db1(xin))))
        self._db_l2 = (corr ** 2).mean()
        S = S * torch.exp(corr)
    return S + torch.exp(base.log_det_noise) * (xi[:, N:N + P].real * math.sqrt(2.0))[None]


MRModelV10._detect = detect_ext


def add_measurement(model, spec):
    """D1 detector branch / D2 per-acquisition latents (offset px, jitter scale, gain)."""
    base = model.base; dev = base.t.device; P = base.det_lam.shape[0]
    if spec.get("detbranch"):
        model.db1 = nn.Linear(P, 32).to(dev); model.db2 = nn.Linear(32, P).to(dev)
        nn.init.zeros_(model.db2.weight); nn.init.zeros_(model.db2.bias)
    if spec.get("latent"):
        model.lat_enc = nn.Sequential(nn.Linear(P, 64), nn.GELU(), nn.Linear(64, 6)).to(dev)
        nn.init.zeros_(model.lat_enc[-1].weight); nn.init.zeros_(model.lat_enc[-1].bias)
        model.register_buffer("lat_sd", torch.tensor([0.5, 0.3, 0.05], device=dev))
    model._lat = None


class MRModelPD(C7.MRModelV7):
    """v9 three-route pooled model with the v10 measurement options (D1, D2)."""
    _detect = detect_ext
    encode = MRModelV10.encode

    def forward(self, seeds, idx, bank, z=None, **kw):
        self._lat = z
        try:
            out = super().forward(seeds, idx, bank, z=None, **kw)
        finally:
            self._lat = None
        if hasattr(self, "db1"):
            out["db_l2"] = self._db_l2
        out.setdefault("budget", out["spec"].new_zeros(())); out.setdefault("fine_l2", out["spec"].new_zeros(()))
        return out

    def n_params(self):
        return int(sum(p.numel() for p in self.parameters()))

    def flops_per_case(self, shots=1024):
        f = flops_pool(self, shots)
        if hasattr(self, "db1"):
            P = self.base.det_lam.shape[0]; f += 3 * shots * 2 * (P * 32 + 32 * P)
        return f


def flops_pool(model, shots=1024):
    """FLOPs per case of a v9 three-route pooled model (every sub-step is a full Strang step)."""
    N, nb, P = model.cfg.N, model.base.nb, model.base.det_lam.shape[0]
    f = 0.0
    for rt in model.routes:
        ps = model.psets[rt.pi]
        for j, k in enumerate(rt.sub_k):
            f += 10 * N * math.log2(N) + 12 * N
            for i, w in rt.br[k]:
                h = int(ps.bmask[i].sum().item())
                f += 2 * (nb * h + h * 2 * nb) + 12 * nb
    f += 3 * (2 * N * P + 30 * P)
    return float(shots * f + 2 * P * P * shots * 3)


def build(D, spec, init="J_s0", src_route=0):
    """MRModelV10 from a trained v7/v8/v9 run: shared calibration + v9 options, routes mapped from src_route."""
    import v9_common as C9
    import train_v7 as T7
    if spec["mode"] == "pool":
        fin0 = json.load(open(os.path.join(C9.V7, "runs", init, "final.json"), encoding="utf-8"))
        if fin0["args"].get("arm") == "V9":
            model, _ = C9.load_run(init, D)
        else:                                                                             # e.g. J_s0: switch the v9 options on (as the v9 seed runs did)
            ck = torch.load(os.path.join(C9.CK7, f"{init}_best.pt"), map_location=DEV, weights_only=False)
            a = dict(fin0["args"]); a.update(arm="V9", opts=["branch", "sinc", "ase1", "det", "drift"], loss_arm="WS")
            model = T7.build(a, D, ck["model"], 0.05)
        model.__class__ = MRModelPD
        model.v10 = dict(spec)
        add_measurement(model, spec)
        model.train()
        return model
    fin = json.load(open(os.path.join(C9.V7, "runs", init, "final.json"), encoding="utf-8"))
    ck = torch.load(os.path.join(C9.CK7, f"{init}_best.pt"), map_location=DEV, weights_only=False)
    a = dict(fin["args"]); a["arm"] = "V9"; a["opts"] = ["sinc", "ase1", "det", "drift"]
    model = T7.build(a, D, ck["model"], 0.05)
    model.__class__ = MRModelV10
    model.setup_v10(spec, src_route)
    return model
