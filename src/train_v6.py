"""v6 physics arms: the multi-route network's open ideas, and the physics network joined to an LL^T map.

    python src/train_v6.py --name PR_s0 --arm parareal --seed 0
    python src/train_v6.py --name P_s0  --arm pool --seed 0
    python src/train_v6.py --name S_s0  --arm single --seed 0
    python src/train_v6.py --name T_s0  --arm trunk --seed 0
    python src/train_v6.py --name J_s0  --arm b2 --bridge sum_seeds --seed 0

Every run starts from scratch exactly like v5 (nominal physics, v2 starting noise, corrections at zero,
v3 stability settings, 2,989 non-band cases, 256 shots, batch 4, 3,000 steps, 300 calibration-only
warm-up steps, selection on the 70 non-band val cases), so the v5 arms (a) and (b2) are direct controls.

Arms
  parareal  Coarse route G (20 layers) predicts, fine route F (77 layers) fills in each 19.25 m segment
            from the coarse state at its start (the boundary-value reading of "how did it get from a to
            b"), and the output is one parareal iteration with a learned gate per segment:
                U1[s+1] = G(U1[s]) + g_s * (F(U0[s]) - G(U0[s])),   U0 = coarse-only trajectory.
            g_s = sigmoid(theta_s) is "how much fine correction this stretch needs" (start 0.88), with a
            small cost 0.01 * mean(g).  The one-segment surprise |F(U0[s]) - G(U0[s])|^2 is the
            consistency term (F is the teacher), so G learns the expected part and F is left with the
            unexpected part.  The first sweep reads the shared calibration and the input as constants.
  pool      (b2) with the field mix replaced by pooled shots: the detector shots of the three routes
            form one weighted sample (weights per route, softmax, start 0.909 / 0.045 / 0.045).  Valid
            by construction, no shot-by-shot agreement needed, no power lost.
  single    One 77-layer network read by all three routes (the user's original idea): R2 and R3 take
            merged steps of the SAME parameters, plus a small per-path correction each (dispersion
            and Kerr splines, a Kerr scale).  The shared network is trained by the fine route only;
            the coarse routes can only change their own per-path corrections and effective Lagrangian.
  trunk     (b2) with a shared trunk: for the first 5 sync segments (96 m) the coarse routes are reset
            to the fine route's state at every sync point.
  --bridge  Joint physics + LL^T (any arm): spectrum = physics spectrum + residual(seeds), map =
            normalise(diag(a) R_phys diag(a) + L L^T) as in src/v6_bridge.py, trained end to end, so the
            map error is shared between the physics and the LL^T head by backpropagation.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v4_common as C4
import v6_common as C6
import train_v5 as T
import v6_bridge as BR
from train_v5 import MRModel, Route, ARMS, N_SYNC, LR_NEW, LAM_DEL, LR, CLIP, atomic_save, rmse, Logger
from v6_common import V6, CK6, DEV
from v5_common import GP0_REF

ARMS.update(parareal=dict(Ks=[77, 20]), pool=dict(Ks=[77, 39, 20], gates=True), single=dict(Ks=[77, 39, 20], gates=True, shared=True),
            trunk=dict(Ks=[77, 39, 20], gates=True))
LR_NEW.update(pool_logits=1e-2, pr_theta=2e-2, pc_disp=3e-3, pc_gamma=1e-3, pc_rho=5e-4)
W_PRG = 0.01
N_TRUNK = 5
EVAL_SHOTS, FINAL_SHOTS = 512, 1024


class RouteV6(Route):
    """Route that can read a shared parameter set as a constant and add its own per-path correction."""

    def ops(self, model, pd, detach=False):
        base, ps = model.base, model.psets[self.pi]
        gP0 = base.gP0().detach() if detach else base.gP0()
        if detach:
            pd = pd.detach()
        dd = (lambda t: t.detach()) if getattr(self, "detach_shared", False) else (lambda t: t)
        disp = dd(ps.disp_corr) + (self.pc_disp if hasattr(self, "pc_disp") else 0)
        gam = dd(ps.gamma_corr) + (self.pc_gamma if hasattr(self, "pc_gamma") else 0)
        Keff = base.Knom[None, :] + (self.Bz @ disp) @ base.disp_basis
        cwr, cwi = dd(ps.c_wr), dd(ps.c_wi)
        cr = ps.ratio * (cwr @ model.fir_cos - cwi @ model.fir_sin)
        ci = ps.ratio * (cwr @ model.fir_sin + cwi @ model.fir_cos)
        logH = torch.complex(self.O @ cr, Keff * self.dz + self.O @ ci)
        gfac = 1 + self.Bz @ gam
        rho = (self.O @ dd(ps.c_rho)) / self.Osum + (self.pc_rho if hasattr(self, "pc_rho") else 0)
        g = gP0 * self.att * gfac * torch.exp(rho)
        gref = GP0_REF * self.att * gfac
        f, k = self.sub_f_t, self.sub_k_t
        Hh = torch.exp(0.5 * f[:, None] * logH[k])
        gdz = (g[k] * f * self.dz)[None, :] * pd[:, None]
        return dict(Keff=Keff, gref=gref, g=g, Hh=Hh, gdz=gdz, logH=logH, pd=pd)


def pooled_stats(Ss, w, eps=1e-20):
    """Weighted pool of per-route shot samples -> mean (B,P), Pearson map in [0,1] (B,P,P).
    Mixture covariance = sum_r w_r (C_r + (m_r - m)(m_r - m)^T): positive semi-definite by construction."""
    Ss = [s.double() for s in Ss]; w = w.double()
    M = Ss[0].shape[1]
    means = [s.mean(1) for s in Ss]
    mean = sum(w[r] * means[r] for r in range(len(Ss)))
    cov = 0
    for r, s in enumerate(Ss):
        X = s - means[r][:, None, :]
        dm = means[r] - mean
        cov = cov + w[r] * (X.transpose(1, 2) @ X / (M - 1) + dm[:, :, None] * dm[:, None, :])
    var = torch.diagonal(cov, dim1=1, dim2=2)
    sd = torch.sqrt(var.clamp_min(eps * (mean ** 2).amax(1, keepdim=True) + 1e-300))
    r_ = cov / (sd[:, :, None] * sd[:, None, :])
    return mean.float(), ((r_ + 1) / 2).float()


class MRModelV6(MRModel):
    def __init__(self, det_lam, arm, device=DEV, noise_init="v2", bridge=None, tr=None):
        super().__init__(det_lam, arm, (), device, noise_init)
        self.v6arm = arm
        self.pooled, self.parareal, self.single = arm == "pool", arm == "parareal", arm == "single"
        self.trunk = N_TRUNK if arm == "trunk" else 0
        if self.R > 1 and (self.pooled or self.parareal):
            self.out_logits.requires_grad_(False)
        if self.pooled:
            self.pool_logits = nn.Parameter(torch.tensor([3.0, 0.0, 0.0], device=device))
        if self.parareal:
            self.joint = False
            self.pr_theta = nn.Parameter(torch.full((N_SYNC,), 2.0, device=device))
        if self.single:
            nz = self.cfg.n_z_knots
            for r, rt in enumerate(self.routes):
                rt.__class__ = RouteV6
                if r > 0:
                    rt.detach_shared = True
                    rt.pc_disp = nn.Parameter(torch.zeros(nz, 3, device=device))
                    rt.pc_gamma = nn.Parameter(torch.zeros(nz, device=device))
                    rt.pc_rho = nn.Parameter(torch.zeros((), device=device))
        self.bridge, self.bridge_on, self.bridge_kind = None, False, None
        if bridge:
            mode, kind = bridge.split("_")
            L0, _ = BR.mean_init(tr, 82)
            pf_ref = BR.phys_feats(*[torch.tensor(v, device=device) for v in (lambda c: (c["spec"], c["map"]))(C6.load_cache("b2_s0", "train"))]) \
                if kind != "seeds" else torch.zeros(10, 164, device=device)
            inp = BR.Inputs(kind, tr["seeds"], pf_ref)
            self.bridge = BR.Bridge(inp.d, L0, mode).to(device)
            self.bridge_on, self.bridge_kind = True, kind
            self.register_buffer("br_mu", inp.mu.to(device)); self.register_buffer("br_sd", inp.sd.to(device))
            self.register_buffer("br_pm", inp.pm.to(device)); self.register_buffer("br_ps", inp.ps.to(device))
        self.to(device)

    # -------------------------------------------------------------- shared-network branch detach
    def _run_joint(self, states, ops, n_traj, trajs):
        if not self.single:
            return super()._run_joint(states, ops, n_traj, trajs)
        # same as MRModel._run_joint, with the shared branch weights read as constants by routes > 0
        base = self.base; band = base.band_idx; nb = base.nb; R = self.R
        Hseq = torch.cat([o["Hh"] for o in ops], 0)[self.jH_idx]
        Gseq = torch.cat([o["gdz"] for o in ops], 1)[:, self.jH_idx].T
        ps = self.psets[0]
        cm = (self.jb_slot > 0)[:, None]
        W1 = ps.bW1[self.jb_idx]; b1 = ps.bb1[self.jb_idx]; W2 = ps.bW2[self.jb_idx]; b2 = ps.bb2[self.jb_idx]
        W1 = torch.where(cm[:, :, None], W1.detach(), W1); W2 = torch.where(cm[:, :, None], W2.detach(), W2)
        b1 = torch.where(cm, b1.detach(), b1); b2 = torch.where(cm, b2.detach(), b2)
        mask = ps.bmask[self.jb_idx]
        B, S = states[0].shape[0], states[0].shape[1]
        cons = []
        for s in range(N_SYNC):
            X = torch.stack(states, 0)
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

    def _sync(self, states, si):
        states, cons = super()._sync(states, si)
        if self.trunk and si < self.trunk:
            states = [states[0]] + [states[0].detach() for _ in range(self.R - 1)]
        return states, cons

    # -------------------------------------------------------------- parareal forward
    def _forward_pr(self, seeds, idx, bank, n_traj, A0):
        base, cfg = self.base, self.cfg
        N = cfg.N; band = base.band_idx
        xi = bank["xi"]
        pd = base.pump_drift(idx)
        if A0 is None:
            A0 = base.input_field(seeds, xi[:, :N], xi[:, N].imag * math.sqrt(2.0))
        rF, rG = self.routes[0], self.routes[1]
        opsF, opsG, opsGd = rF.ops(self, pd), rG.ops(self, pd), rG.ops(self, pd, detach=True)
        x = A0.detach(); U0 = [x]
        for s in range(N_SYNC):
            a_, b_ = rG.seg_ranges[s]
            for j in range(a_, b_):
                x = self._sub(1, x, j, opsGd["Hh"], opsGd["gdz"])
            U0.append(x)
        Cs, cons, pieces = [], [], []
        for s in range(N_SYNC):
            x = U0[s]
            pc, js = ([x[:, :n_traj]], []) if n_traj else (None, None)
            a_, b_ = rF.seg_ranges[s]
            for j in range(a_, b_):
                x = self._sub(0, x, j, opsF["Hh"], opsF["gdz"])
                if n_traj:
                    pc.append(x[:, :n_traj]); js.append(j)
            Cs.append(x - U0[s + 1])
            fb = x.detach().index_select(-1, band); gb = U0[s + 1].index_select(-1, band)
            num = ((fb - gb).abs() ** 2).mean(1)
            den = 0.5 * ((fb.abs() ** 2).mean(1) + (gb.abs() ** 2).mean(1)).detach()
            cons.append((num / (den + 1e-12)).mean()[None])
            if n_traj:
                pieces.append((torch.stack(pc, 0), js))
        g = torch.sigmoid(self.pr_theta)
        x = A0; U1 = [x]
        mode = getattr(self, "pr_mode", "band_norm")
        for s in range(N_SYNC):
            a_, b_ = rG.seg_ranges[s]
            for j in range(a_, b_):
                x = self._sub(1, x, j, opsG["Hh"], opsG["gdz"])
            c = Cs[s]
            if "band" in mode:                                                             # correction inside the MI band only
                c = torch.zeros_like(c).index_copy(-1, band, c.index_select(-1, band))
            y = x + g[s] * c
            if "norm" in mode:                                                             # energy conservation (lossless frame)
                y = y * torch.sqrt((x.abs() ** 2).sum(-1, keepdim=True) / (y.abs() ** 2).sum(-1, keepdim=True).clamp_min(1e-30))
            x = y
            U1.append(x)
        out = dict(pd=pd, states=[x, U0[-1]], ops=[opsF, opsG], Aout=x, cons=torch.stack(cons, 0))
        if n_traj:
            out["U"] = [None, torch.stack([u[:, :n_traj] for u in U0], 0)]
            out["pieces"] = pieces
            out["U1"] = torch.stack([u[:, :n_traj] for u in U1], 0)
        return out

    # -------------------------------------------------------------- forward
    def _detect(self, Af, idx, xi):
        base, N = self.base, self.cfg.N
        P = base.det_lam.shape[0]
        sc = (base.gain(idx) * math.exp(-base.alpha * self.cfg.L))[:, None, None]
        eta = torch.exp(base.log_det_noise) * (xi[:, N:N + P].real * math.sqrt(2.0))[None]
        return base.detect(Af) * sc + eta

    def forward(self, seeds, idx, bank, n_traj=0, use_ckpt=True, A0=None, per_route=False, fields_only=False, want_r1=False):
        if self.parareal:
            out = self._forward_pr(seeds, idx, bank, n_traj, A0)
        else:
            out = super().forward(seeds, idx, bank, n_traj=n_traj, use_ckpt=use_ckpt, A0=A0, fields_only=True)
        if fields_only:
            return out
        base, xi = self.base, bank["xi"]

        def stats(Af):
            mean, rmap = T.shot_stats(self._detect(Af, idx, xi))
            return mean + base.bg, rmap
        if self.pooled:
            mean, rmap = pooled_stats([self._detect(u, idx, xi) for u in out["states"]], torch.softmax(self.pool_logits, 0))
            out["spec"], out["map"] = mean + base.bg, rmap
        else:
            out["spec"], out["map"] = stats(out["Aout"])
        if per_route and len(out["states"]) > 1:
            out["route_stats"] = [stats(u) for u in out["states"]]
        if self.bridge is not None and self.bridge_on:
            out["phys_spec"], out["phys_map"] = out["spec"], out["map"]
            if self.bridge_kind == "seeds":
                pf = torch.zeros(seeds.shape[0], 164, device=seeds.device)
            else:
                pf = BR.phys_feats(out["spec"].detach().clamp_min(1e-4), out["map"].detach())
            inp = BR.Inputs.__new__(BR.Inputs)
            inp.kind, inp.mu, inp.sd, inp.pm, inp.ps, inp.pv = self.bridge_kind, self.br_mu, self.br_sd, self.br_pm, self.br_ps, None
            b = self.bridge(inp(seeds, pf), out["spec"], out["map"])
            out["spec"], out["map"] = b["spec"], b["map"]
            if "a" in b:
                out["bridge_a"] = b["a"]
        return out

    # -------------------------------------------------------------- losses
    def del_terms(self, o):
        base = self.base
        if self.parareal:
            res = []
            rF, rG = self.routes
            KF = o["ops"][0]["Keff"] + rF.dl_curve(base)[None, :]
            gF = o["ops"][0]["gref"] * (1 + rF.dl_d)
            tot, nn_ = 0.0, 0
            for U, js in o["pieces"]:
                n = U.shape[0] - 1
                if n < 2:
                    continue
                kk = torch.tensor([rF.sub_k[j] for j in js], device=U.device)
                h = torch.tensor([rF.sub_f[j] * rF.dz for j in js], dtype=base.rdtype, device=U.device)
                tot = tot + (n - 1) * C4.del_general(U, h, KF[kk], gF[kk], o["ops"][0]["pd"], base.band_idx)
                nn_ += n - 1
            res.append(tot / max(nn_, 1))
            KG = o["ops"][1]["Keff"] + rG.dl_curve(base)[None, :]
            gG = o["ops"][1]["gref"] * (1 + rG.dl_d)
            hG = torch.full((rG.K,), rG.dz, dtype=base.rdtype, device=KG.device)
            res.append(C4.del_general(o["U"][1], hG, KG, gG, o["ops"][1]["pd"].detach(), base.band_idx))
            return res
        if self.trunk:
            res = []
            for r, rt in enumerate(self.routes):
                Kz = o["ops"][r]["Keff"] + rt.dl_curve(base)[None, :]
                gz = o["ops"][r]["gref"] * (1 + rt.dl_d)
                h = torch.full((rt.K,), rt.dz, dtype=base.rdtype, device=Kz.device)
                k0 = 0 if r == 0 else int(math.ceil(self.trunk * rt.K / N_SYNC - 1e-9))
                res.append(C4.del_general(o["U"][r][k0:], h[k0:], Kz[k0:], gz[k0:], o["ops"][r]["pd"], base.band_idx))
            return res
        return super().del_terms(o)

    def penalties(self):
        p = super().penalties()
        if self.parareal:
            p["pr_gate"] = W_PRG * torch.sigmoid(self.pr_theta).mean()
        if self.single:
            p["pc"] = 1e-2 * sum((rt.pc_disp ** 2).mean() + (rt.pc_gamma ** 2).mean() + rt.pc_rho ** 2 for rt in self.routes[1:])
        return p


# ---------------------------------------------------------------------------------- build / opt
def build_from_args(args, D, split_bounds=None, tr=None):
    a = args if isinstance(args, dict) else vars(args)
    if a.get("bridge") and tr is None:
        tr = D.torch(a.get("train", "train"))
    if a["arm"] in ("parareal", "pool", "single", "trunk") or a.get("bridge"):
        m = MRModelV6(D.ds.wl, a["arm"], DEV, a.get("noise_init", "v2"), a.get("bridge"), tr)
        m.pr_mode = a.get("pr_mode", "band_norm")
        return m
    return T.build(a["arm"], D, split_bounds, a.get("noise_init", "v2"))


def make_opt(model):
    calib_ids = {id(p) for p in model.base.param_groups()["calib"]}
    groups = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = n.split(".")[-1]
        if n.startswith("bridge."):
            groups.append(dict(params=[p], lr=1e-3, base_lr=1e-3, name=n, calib=True, sliced=False)); continue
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


def describe6(model):
    d = {}
    with torch.no_grad():
        d["learned"] = {k: v for k, v in model.base.summary().items() if isinstance(v, float)}
        if model.R > 1 and not getattr(model, "parareal", False) and not getattr(model, "pooled", False):
            d["route_weights"] = model.region_weights().cpu().numpy().tolist(); d["region_nm"] = model.region_nm
        if model.R > 1:
            g = model.gates()
            d["gates"] = g.cpu().numpy().tolist() if g is not None else None
            d["sync_z_m"] = [(s + 1) * model.cfg.L / N_SYNC * 1000 for s in range(N_SYNC)]
            d["dl"] = [dict(K=rt.K, delta=float(rt.dl_d), c_rms=float((rt.dl_scale * (rt.Bdl @ rt.dl_c)).pow(2).mean().sqrt())) for rt in model.routes]
        if getattr(model, "pooled", False):
            d["pool_weights"] = torch.softmax(model.pool_logits, 0).cpu().numpy().tolist()
        if getattr(model, "parareal", False):
            d["pr_gate"] = torch.sigmoid(model.pr_theta).cpu().numpy().tolist()
        if getattr(model, "single", False):
            d["per_path"] = [dict(K=rt.K, pc_disp_rms=float(rt.pc_disp.pow(2).mean().sqrt()), pc_gamma=rt.pc_gamma.cpu().numpy().tolist(),
                                  pc_rho=float(rt.pc_rho)) for rt in model.routes[1:]]
    return d


# ---------------------------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--bridge", default=None, choices=[None, "sum_seeds", "llt_seeds", "sum_both", "llt_both", "sum_phys", "llt_phys"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--B", type=int, default=4); ap.add_argument("--shots", type=int, default=256)
    ap.add_argument("--train", default="train"); ap.add_argument("--kappa", type=float, default=0.1)
    ap.add_argument("--warm", type=int, default=300); ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--noise-init", default="v2"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--phys-aux", type=float, default=0.0, help="joint runs: weight of an extra data loss on the physics output alone")
    ap.add_argument("--pr-mode", default="band_norm", choices=["full", "band", "norm", "band_norm"], help="parareal: correction in the MI band only and/or energy-conserving")
    a = ap.parse_args()
    global EVAL_SHOTS, FINAL_SHOTS
    if a.smoke:
        EVAL_SHOTS, FINAL_SHOTS = 8, 8
    out = os.path.join(V6, "runs", a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already finished"); return
    log = Logger(os.path.join(out, "log.txt"))
    torch.manual_seed(a.seed)
    D = C.V5Data()
    tr = D.torch(a.train); va = D.torch("val_nb")
    if a.smoke:
        va = {k: v[:4] for k, v in va.items()}
    model = build_from_args(a, D, tr=tr)
    opt = make_opt(model)
    gen = torch.Generator().manual_seed(a.seed + 100)
    state = dict(step=0, elapsed=0.0, hist=[], gn=[], best=float("inf"), best_step=-1, last_ck=0.0, skipped=0, t_step=[])
    ck_path, best_path = os.path.join(CK6, f"{a.name}.pt"), os.path.join(CK6, f"{a.name}_best.pt")

    def save(path):
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state, gen=gen.get_state(), args=vars(a)), path)

    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; gen.set_state(ck["gen"].cpu())
        log(f"[{a.name}] RESUMED at step {state['step']} ({state['elapsed'] / 60:.1f} min)")
    else:
        bon = getattr(model, "bridge_on", False)
        if bon:
            model.bridge_on = False
        T.fit_scale(model, tr)
        if bon:
            model.bridge_on = True
        npar = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"[{a.name}] {vars(a)} | routes {model.Ks} | params {npar} | log_scale {model.base.log_scale.item():.3f} bg {model.base.bg.item():.4f}")
        C.jdump(dict(args=vars(a), n_params=npar, w_prg=W_PRG, n_trunk=N_TRUNK), os.path.join(out, "config.json"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if not state["hist"]:
        vs, vm, _ = T.val_rmse(model, va, n_shots=EVAL_SHOTS)
        state["hist"].append(dict(step=0, val_spec=vs, val_map=vm))
        log(f"[{a.name}] step 0 | VAL spec {vs:.4f} map {vm:.4f}")
    t0 = time.time() - state["elapsed"]
    params = [p for g in opt.param_groups for p in g["params"]]
    run = dict(s=0.0, mp=0.0, d=0.0, c=0.0, ps=0.0, pm=0.0, n=0)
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
            bank = model.draw_bank(a.shots, gen)
        bi = torch.randint(0, n_tr, (a.B,), generator=gen).to(DEV)
        o = model(tr["seeds"][bi], tr["idx"][bi], bank, n_traj=16, use_ckpt=False)
        ls, lm = rmse(o["spec"], tr["spec"][bi]), rmse(o["map"], tr["map"][bi])
        dels = model.del_terms(o)
        dl = sum(dels)
        loss = ls + lm + sum(model.penalties().values()) + LAM_DEL * dl
        if a.phys_aux > 0 and "phys_spec" in o:
            loss = loss + a.phys_aux * (rmse(o["phys_spec"], tr["spec"][bi]) + rmse(o["phys_map"], tr["map"][bi]))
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
                if g.get("sliced"):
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
            if "phys_spec" in o:
                run["ps"] += rmse(o["phys_spec"], tr["spec"][bi]).item(); run["pm"] += rmse(o["phys_map"], tr["map"][bi]).item()
        else:
            opt.zero_grad(set_to_none=True); state["skipped"] += 1
        state["gn"].append([state["step"], math.sqrt(sq) if ok else float("nan"), ls.item(), lm.item()] + [x.item() for x in dels])
        state["step"] += 1
        state["t_step"].append(time.time() - ts)
        el = time.time() - t0; state["elapsed"] = el
        if state["step"] % a.eval_every == 0 or state["step"] >= a.steps:
            vs, vm, vc = T.val_rmse(model, va, n_shots=EVAL_SHOTS)
            tot = vs + vm; n = max(run["n"], 1)
            rec = dict(step=state["step"], t_min=el / 60, train_spec=run["s"] / n, train_map=run["mp"] / n, train_del=run["d"] / n, train_cons=run["c"] / n,
                       val_spec=vs, val_map=vm, gP0=float(model.base.gP0()), noise_db=float(model.base.noise_db), seed_db=float(model.base.seed_db),
                       grad_norm=math.sqrt(sq), skipped=state["skipped"])
            extra = ""
            with torch.no_grad():
                if getattr(model, "parareal", False):
                    g_ = torch.sigmoid(model.pr_theta); rec["pr_gate"] = g_.cpu().numpy().round(3).tolist()
                    extra += f" | gate mean {float(g_.mean()):.3f} min {float(g_.min()):.3f}"
                if getattr(model, "pooled", False):
                    rec["pool_w"] = torch.softmax(model.pool_logits, 0).cpu().numpy().round(3).tolist(); extra += f" | pool w {rec['pool_w']}"
                if model.R > 1 and model.gates() is not None:
                    rec["gate_mean"] = model.gates().mean(1).cpu().numpy().round(4).tolist(); extra += f" | gates {rec['gate_mean']}"
                if "phys_spec" in o:
                    rec["train_phys_spec"], rec["train_phys_map"] = run["ps"] / n, run["pm"] / n
                    extra += f" | physics alone (train) {rec['train_phys_spec']:.4f} / {rec['train_phys_map']:.4f}"
            if lc is not None:
                extra = f" | cons {rec['train_cons']:.3e}" + extra
            state["hist"].append(rec); run = dict(s=0.0, mp=0.0, d=0.0, c=0.0, ps=0.0, pm=0.0, n=0)
            if math.isfinite(tot) and tot < state["best"] and state["step"] > a.warm:
                state["best"], state["best_step"] = tot, state["step"]; save(best_path)
            log(f"[{a.name}] step {state['step']} t={el / 60:.1f}m ({np.mean(state['t_step'][-a.eval_every:]):.2f}s/step) | train spec {rec['train_spec']:.4f} "
                f"map {rec['train_map']:.4f} del {rec['train_del']:.2e} | VAL spec {vs:.4f} map {vm:.4f} | gP0 {rec['gP0']:.2f} noise {rec['noise_db']:.1f}dB "
                f"seed {rec['seed_db']:.1f}dB |g| {math.sqrt(sq):.2e} skip {state['skipped']}{extra}")
            C.jdump(state["hist"], os.path.join(out, "history.json"))
        if el - state["last_ck"] >= 600:
            state["last_ck"] = el; save(ck_path)
    save(ck_path)
    finalize(a, model, D, va, state, out, log)


def finalize(a, model, D, va, state, out, log):
    best_path = os.path.join(CK6, f"{a.name}_best.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEV, weights_only=False)["model"])
    model.eval()
    mean = D.train_mean(a.train)
    tspec, tmap = va["spec"].cpu().numpy(), va["map"].cpu().numpy()
    p = T.predict(model, va["seeds"], va["idx"], FINAL_SHOTS, 2024, B=4, per_route=True)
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
        fin["cons_vs_z"] = p["cons"].tolist()
    if getattr(model, "bridge", None) is not None:
        model.bridge_on = False
        pp = T.predict(model, va["seeds"], va["idx"], FINAL_SHOTS, 2024, B=4)
        fin["val_nb_physics_alone"] = C.summarize(C.per_case(pp["spec"], pp["map"], tspec, tmap, mean["spec"], mean["map"]))
        model.bridge_on = True
    for key, fn in (("chaos", lambda: T.chaos(model, va)), ("describe", lambda: describe6(model)), ("del_val", lambda: del_val(model, va))):
        try:
            fin[key] = fn()
        except Exception as e:
            fin[key + "_error"] = repr(e)
    C.jdump(fin, os.path.join(out, "final.json"))
    ch = fin.get("chaos", {}).get("out", float("nan"))
    extra = ""
    if "val_nb_physics_alone" in fin:
        extra = f" | physics alone {fin['val_nb_physics_alone']['spec_rmse']:.4f} / {fin['val_nb_physics_alone']['map_rmse']:.4f}"
    log(f"[{a.name}] FINAL best step {state['best_step']}/{state['step']}: VAL(non-band) spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} "
        f"skill {met['map_skill']:.3f} valid {met['map_valid_frac']:.2f}{extra} | grad median {fin['grad']['median']:.3g} >1e3 "
        f"{100 * fin['grad']['frac_gt_1e3']:.1f}% | chaos {ch:.2f} | {fin['sec_per_step']:.2f} s/step | peak {fin['peak_mem_gb']} GB")


def del_val(model, va, n=8, shots=16):
    """DEL residual per route (relative, MI band) on 8 val cases."""
    bank = model.draw_bank(shots, torch.Generator().manual_seed(12))
    with torch.no_grad():
        o = model(va["seeds"][:n], va["idx"][:n], bank, n_traj=shots, use_ckpt=False, fields_only=True)
    with torch.enable_grad():
        d = model.del_terms(o)
    return [float(x) for x in d]


if __name__ == "__main__":
    main()
