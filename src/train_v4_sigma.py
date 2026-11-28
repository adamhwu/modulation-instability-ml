"""v4 P6: entropy-guided branching (re-sigma-ization) in the v3 sigma cone.

    python src/train_v4_sigma.py --name P6a --steps 600                         # control: fixed 65 paths
    python src/train_v4_sigma.py --name P6b --regrow 122,132 --steps 600        # dH/dz peaks (P0b)
    python src/train_v4_sigma.py --name P6c --regrow 51,103 --steps 600         # fixed 1/3, 2/3 of depth
v3 sigma setup: LNA to layer 11 (all 297 band bins + pump jitter column), top r = 32 directions
(rotation detached), 2r+1 paths with fixed unscented weights (kappa 1), per-path DEL lambda 0.1 with
the fixed-reference gamma*P0, gamma*P0 prior.  Regrowth at layer k: weighted mean mu and covariance
of the current paths restricted to the MI band (594 real dims) + the carried diagonal D of variance
discarded so far; top r' eigen-directions (detached) -> 2r'+1 new points mu +- sqrt((r'+kappa) lam_k) v_k,
lam_k = v_k^T Sigma v_k (differentiable); r' = 32 -> 64 -> 96.  The newly discarded diagonal is carried
forward (scaled by the local variance gain of the resolved paths, smoothed over +-8 bins) and added
at the detector as independent Gaussian intensity terms.  Val only.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C
from v4_common import V2, V4, CK4, DEV, GP0_REF, GP0_PRIOR_SIGMA
from physics import MIModel, PhysConfig
from data import Dataset
from train import LR, CLIP, atomic_save, draw_xi, rmse, evaluate, Logger
import statprop as sp

KAPPA = 1.0


def smooth_var(Xb, w):
    """per-bin variance of complex band deviations Xb (B,P,nb) with weights w (P,), smoothed +-8 bins."""
    v = (w[None, :, None] * (Xb.real ** 2 + Xb.imag ** 2)).sum(1)                 # (B,nb)
    k = torch.ones(1, 1, 17, dtype=v.dtype, device=v.device) / 17
    return torch.nn.functional.conv1d(v[:, None], k, padding=8)[:, 0]


class Branching:
    def __init__(self, m, regrow=(), r_sched=(32, 64, 96), k_star=11, max_del_paths=65, carry=True, spread=None, gain_clip=(1e-2, 1e4), d_cap=None):
        self.m = m
        self.sm = sp.StatModel(m, GP0_REF, mode="sigma", k_star=k_star, n_bins=m.nb)
        self.regrow = list(regrow)
        self.r_sched = list(r_sched)
        self.ks = k_star
        self.max_del_paths = max_del_paths
        self.carry, self.spread = carry, spread
        self.gain_clip, self.d_cap = gain_clip, d_cap     # d_cap='resolved': carried variance per bin <= resolved variance          # spread: fixed c for regrown points (None = sqrt(r'+kappa))
        self.info = {}

    def __call__(self, seeds, idx, want_del=False, ckpt=True):
        m, sm = self.m, self.sm
        band = m.band_idx
        pd = m.pump_drift(idx)
        A0 = sp.input_mean(m, seeds)
        W0 = sp.input_columns(m, sm.basis)[None].expand(seeds.shape[0], -1, -1)
        A, W, traj1, logH = sp.lna_run(m, A0, W0, pd, k1=self.ks, want_traj=want_del, ckpt=ckpt)
        r = self.r_sched[0]
        pts, wts, frac = sp.sigma_points(A, W, r, KAPPA)
        # discarded diagonal at the switch (band only; detached bookkeeping)
        with torch.no_grad():
            Wb = W.index_select(-1, band)
            cols = (pts[:, 1:r + 1] - pts[:, :1]) / math.sqrt(r + KAPPA)
            Cb = cols.index_select(-1, band)
            D_re = ((Wb.real ** 2).sum(1) - (Cb.real ** 2).sum(1)).clamp_min(0)
            D_im = ((Wb.imag ** 2).sum(1) - (Cb.imag ** 2).sum(1)).clamp_min(0)
            var_ref = smooth_var(Cb, torch.full((r,), 1.0, dtype=Cb.real.dtype, device=Cb.device))   # UT covariance = sum_k col col^T
            if not self.carry:
                D_re, D_im = D_re * 0, D_im * 0
        segs = []
        k0 = self.ks
        boundaries = [k for k in self.regrow if k > self.ks] + [m.K]
        dels, nl = [], []
        info = dict(frac_switch=float(frac.mean()), regrow=[])
        for si, k1 in enumerate(boundaries):
            Af, traj, _ = sp.paths_run(m, pts, pd, k0, k1, want_traj=want_del, ckpt=ckpt)
            if want_del:
                npth = min(pts.shape[1], self.max_del_paths)
                U = sp.states_for_del(pts[:, :npth], traj[:, :, :npth], logH, k0)
                dels.append(sp.del_fixed_ref(m, U, k0, pd, GP0_REF)); nl.append(k1 - k0)
            if k1 == m.K:
                break
            # ---- regrowth at layer k1 ----
            r_new = self.r_sched[min(si + 1, len(self.r_sched) - 1)]
            w = wts.to(Af.real.dtype)
            mu = (w[None, :, None] * Af).sum(1)                                   # (B,N)
            X = Af - mu[:, None]
            Xb = X.index_select(-1, band)                                         # (B,P,nb)
            with torch.no_grad():
                var_now = smooth_var(Xb, w)
                gain = (var_now / var_ref.clamp_min(1e-30)).clamp(*self.gain_clip)
                D_re, D_im = D_re * gain, D_im * gain
                if self.d_cap == "resolved":
                    capv = 0.5 * var_now
                    D_re, D_im = torch.minimum(D_re, capv), torch.minimum(D_im, capv)
                out_frac = float(((w[None, :, None] * (X.real ** 2 + X.imag ** 2)).sum((1, 2)) - (w[None, :, None] * (Xb.real ** 2 + Xb.imag ** 2)).sum((1, 2))).sum()
                                 / (w[None, :, None] * (X.real ** 2 + X.imag ** 2)).sum().clamp_min(1e-30))
            Xr = torch.cat([Xb.real, Xb.imag], -1).double()                       # (B,P,2nb)
            Sig = torch.einsum("p,bpi,bpj->bij", w.double(), Xr, Xr)
            Dd = torch.cat([D_re, D_im], -1).double()
            Sig_t = Sig + torch.diag_embed(Dd)
            ev, V = torch.linalg.eigh(Sig_t.detach())
            V = V[:, :, -r_new:].flip(-1)                                         # (B,2nb,r') detached
            lam = torch.einsum("bik,bij,bjk->bk", V, Sig, V) + torch.einsum("bik,bi->bk", V ** 2, Dd)  # differentiable via Sig
            with torch.no_grad():
                resid = (torch.diagonal(Sig_t, dim1=1, dim2=2) - (V ** 2 * lam[:, None, :]).sum(-1)).clamp_min(0)
                nb = band.numel()
                D_re, D_im = resid[:, :nb].to(D_re.dtype), resid[:, nb:].to(D_im.dtype)
                frac_kept = float((lam.sum(-1) / torch.diagonal(Sig_t, dim1=1, dim2=2).sum(-1)).mean())
            dirs = torch.complex(V[:, :nb].transpose(1, 2), V[:, nb:].transpose(1, 2)).to(Af.dtype)   # (B,r',nb)
            # floor at 1e-4 x the top eigenvalue: sqrt(lam) has an unbounded gradient at lam -> 0 (v4 assumption 82)
            amp = torch.sqrt(torch.maximum(lam, 1e-4 * lam.max(-1, keepdim=True).values.detach())).to(Af.real.dtype)
            c = math.sqrt(r_new + KAPPA) if self.spread is None else self.spread
            dfull = torch.zeros(Af.shape[0], r_new, Af.shape[-1], dtype=Af.dtype, device=Af.device)
            dfull = dfull.index_copy(-1, band, dirs * amp[:, :, None].to(Af.dtype))
            pts = torch.cat([mu[:, None], mu[:, None] + c * dfull, mu[:, None] - c * dfull], 1)
            wts = torch.full((2 * r_new + 1,), 1 / (2 * c ** 2), dtype=torch.float64, device=Af.device)
            wts[0] = 1 - r_new / c ** 2          # = kappa/(r'+kappa) for the standard spread
            with torch.no_grad():
                Cb = (dfull.index_select(-1, band))
                var_ref = smooth_var(Cb, torch.full((r_new,), 1.0, dtype=Cb.real.dtype, device=Cb.device))
            info["regrow"].append(dict(layer=k1, r=r_new, frac_kept=frac_kept, out_of_band_frac=out_frac,
                                       carried_diag_frac=float(Dd.sum() / torch.diagonal(Sig_t.detach(), dim1=1, dim2=2).sum())))
            k0 = k1
        # ---- detector statistics: UT of the paths + carried diagonal as independent Gaussian terms ----
        spec, mp = self.stats(Af, wts, idx, D_re, D_im, var_ref, k0)
        out = dict(spec=spec, map=mp, pd=pd, frac=frac.mean())
        if want_del:
            d = sum(di * n for di, n in zip(dels, nl)) / sum(nl)
            if self.ks > 1:
                U1 = sp.states_for_del(A0, traj1, logH, 0)[:, :, None, :]
                d = (d * (m.K - self.ks) + sp.del_fixed_ref(m, U1, 0, pd, GP0_REF) * self.ks) / m.K
            out["del"] = d
        self.info = info
        return out

    def stats(self, Af, wts, idx, D_re, D_im, var_ref, k_last):
        m = self.m
        band = m.band_idx
        sc = sp._scale(m, idx)
        S = m.detect(Af).double() * sc[:, None, None]
        mean = (wts[None, :, None] * S).sum(1)
        X = S - mean[:, None]
        cov = torch.einsum("s,bsi,bsj->bij", wts, X, X)
        if self.regrow and k_last != self.ks:
            with torch.no_grad():
                w = wts.to(Af.real.dtype)
                mu = (w[None, :, None] * Af).sum(1)
                Xb = (Af - mu[:, None]).index_select(-1, band)
                vn = smooth_var(Xb, w)
                gain = (vn / var_ref.clamp_min(1e-30)).clamp(*self.gain_clip)
                Dr, Di = (D_re * gain).double(), (D_im * gain).double()
                if self.d_cap == "resolved":
                    Dr, Di = torch.minimum(Dr, 0.5 * vn.double()), torch.minimum(Di, 0.5 * vn.double())
                a = mu.index_select(-1, band).to(torch.complex128)
                dI = Dr + Di
                vI = 4 * a.real ** 2 * Dr + 4 * a.imag ** 2 * Di + 2 * Dr ** 2 + 2 * Di ** 2
                Kd = m.det_matrix().index_select(-1, band).double()
            mean = mean + sc[:, None] * (dI @ Kd.T)
            cov = cov + sc[:, None, None] ** 2 * torch.einsum("pi,bi,qi->bpq", Kd, vI, Kd)
        cov = cov + torch.exp(2 * m.log_det_noise).double() * torch.eye(S.shape[-1], dtype=cov.dtype, device=cov.device)
        return (mean + m.bg).to(m.rdtype), sp.pearson01(mean, cov).to(m.rdtype)


@torch.no_grad()
def eval_det(br, split, B=4, keep=False):
    S, M = [], []
    for i in range(0, split["seeds"].shape[0], B):
        o = br(split["seeds"][i:i + B], split["idx"][i:i + B], ckpt=False)
        S.append(o["spec"]); M.append(o["map"])
    s, mp = torch.cat(S), torch.cat(M)
    r = dict(spec_rmse=rmse(s, split["spec"]).item(), map_rmse=rmse(mp, split["map"]).item())
    if keep:
        r["pred_spec"], r["pred_map"] = s.float().cpu().numpy(), mp.float().cpu().numpy()
    return r


@torch.no_grad()
def fidelity(br, m, va, n=10, shots=4096):
    """map / spectrum gap between the deterministic statistics and 4,096-shot Monte Carlo (same params)."""
    o = eval_det(br, {k: v[:n] for k, v in va.items()}, keep=True)
    mc = C.mc_predict(m, va["seeds"][:n], va["idx"][:n], shots, seed=4242, B=2)
    return dict(map_gap=C.rmse_np(o["pred_map"], mc[1]), spec_gap=C.rmse_np(o["pred_spec"], mc[0]), info=br.info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--regrow", default="")
    ap.add_argument("--steps", type=int, default=600); ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--init", default=None); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = os.path.join(V4, "runs", a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already finished"); return
    log = Logger(os.path.join(out, "log.txt"))
    torch.manual_seed(a.seed)
    ds = Dataset()
    tr = ds.torch_split("train", DEV); va = ds.torch_split("val", DEV)
    if a.smoke:
        va = {k: v[:4] for k, v in va.items()}
    cfgd = json.load(open(os.path.join(V2, "ABC_s0", "config.json")))["cfg"]
    from train_v4 import MIModelV4
    seed_corr = False
    src = a.init or os.path.join(V2, "checkpoints", "ABC_s0_best.pt")
    sd = torch.load(src, map_location=DEV, weights_only=False)["model"]
    if any(k.startswith("seed_pow_coef") for k in sd):
        seed_corr = True
    if os.path.exists(src.replace("_best.pt", ".pt")) and a.init:
        args0 = torch.load(src.replace("_best.pt", ".pt"), map_location="cpu", weights_only=False).get("args", {})
        if args0.get("cond") in ("prior", "prior_seed") or args0.get("jit_cap"):
            cfgd = dict(cfgd, pump_jitter_max=0.01)
    m = MIModelV4(PhysConfig(**cfgd), ds.wl, "ABC", DEV, seed_corr=seed_corr)
    m.load_state_dict(sd, strict=False)
    regrow = [int(x) for x in a.regrow.split(",") if x]
    br = Branching(m, regrow=regrow)
    groups = []
    for n, p in m.named_parameters():
        if not p.requires_grad:
            continue
        k0 = n.split(".")[0]
        lr = LR["branch"] if k0 == "branches" else LR.get(k0, 0.02 if k0.startswith("seed_p") else None)
        groups.append(dict(params=[p], lr=lr, base_lr=lr, name=n))
    opt = torch.optim.Adam(groups, betas=(0.9, 0.99))
    gen = torch.Generator().manual_seed(a.seed + 100)
    state = dict(step=0, elapsed=0.0, hist=[], gn=[], best=float("inf"), best_step=-1, last_ck=0.0, skipped=0, t_step=[])
    ck_path, best_path = os.path.join(CK4, f"{a.name}.pt"), os.path.join(CK4, f"{a.name}_best.pt")

    def save(path):
        atomic_save(dict(model=m.state_dict(), opt=opt.state_dict(), state=state, gen=gen.get_state(), args=vars(a)), path)

    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; gen.set_state(ck["gen"].cpu())
        log(f"[{a.name}] RESUMED at step {state['step']}")
    else:
        log(f"[{a.name}] {vars(a)} init {src} seed_corr {seed_corr}")
        C.jdump(dict(args=vars(a), cfg=cfgd, init=src), os.path.join(out, "config.json"))
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        state["fid_init"] = fidelity(br, m, va, n=min(10, va["seeds"].shape[0]), shots=64 if a.smoke else 4096)
        log(f"[{a.name}] init fidelity vs 4096-shot MC: map gap {state['fid_init']['map_gap']:.4f} spec gap {state['fid_init']['spec_gap']:.4f} {state['fid_init']['info']}")
        ev = eval_det(br, va)
        state["hist"].append(dict(step=0, val_spec=ev["spec_rmse"], val_map=ev["map_rmse"]))
        log(f"[{a.name}] step 0 | VAL spec {ev['spec_rmse']:.4f} map {ev['map_rmse']:.4f}")
    t0 = time.time() - state["elapsed"]
    params = [p for g in opt.param_groups for p in g["params"]]
    run = dict(s=0.0, mp=0.0, d=0.0, n=0)
    while state["step"] < a.steps:
        ts = time.time()
        frac = state["step"] / a.steps
        mult = 1.0 if frac < 0.7 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.7) / 0.3))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        bi = torch.randint(0, tr["seeds"].shape[0], (a.B,), generator=gen).to(DEV)
        o = br(tr["seeds"][bi], tr["idx"][bi], want_del=True)
        ls, lm = rmse(o["spec"], tr["spec"][bi]), rmse(o["map"], tr["map"][bi])
        loss = ls + lm + sum(m.correction_penalty().values()) + 0.1 * o["del"]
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
            opt.step(); run["s"] += ls.item(); run["mp"] += lm.item(); run["d"] += float(o["del"]); run["n"] += 1
        else:
            opt.zero_grad(set_to_none=True); state["skipped"] += 1
        state["gn"].append([state["step"], math.sqrt(sq) if ok else float("nan"), float(ls), float(lm)])
        state["step"] += 1; state["t_step"].append(time.time() - ts)
        el = time.time() - t0; state["elapsed"] = el
        if state["step"] % a.eval_every == 0 or state["step"] >= a.steps:
            ev = eval_det(br, va); n = max(run["n"], 1); tot = ev["spec_rmse"] + ev["map_rmse"]
            rec = dict(step=state["step"], t_min=el / 60, train_spec=run["s"] / n, train_map=run["mp"] / n, train_del=run["d"] / n,
                       val_spec=ev["spec_rmse"], val_map=ev["map_rmse"], gP0=float(m.gP0()), grad_norm=math.sqrt(sq),
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None)
            state["hist"].append(rec); run = dict(s=0.0, mp=0.0, d=0.0, n=0)
            if tot < state["best"]:
                state["best"], state["best_step"] = tot, state["step"]; save(best_path)
            log(f"[{a.name}] step {state['step']} t={el/60:.1f}m ({np.mean(state['t_step'][-a.eval_every:]):.2f}s/step) | train spec {rec['train_spec']:.4f} map {rec['train_map']:.4f} "
                f"del {rec['train_del']:.2e} | VAL spec {ev['spec_rmse']:.4f} map {ev['map_rmse']:.4f} | gP0 {rec['gP0']:.2f} |g| {math.sqrt(sq):.2e} mem {rec['peak_mem_gb']}")
            C.jdump(state["hist"], os.path.join(out, "history.json"))
        if el - state["last_ck"] >= 600:
            state["last_ck"] = el; save(ck_path)
    save(ck_path)
    if os.path.exists(best_path):
        m.load_state_dict(torch.load(best_path, map_location=DEV, weights_only=False)["model"])
    ref = C.ref_rmse(ds, "val")
    ev = eval_det(br, va, keep=True)
    met = C.all_metrics(ev["pred_spec"], ev["pred_map"], va["spec"].cpu().numpy(), va["map"].cpu().numpy(), ref)
    mcs, mcm = C.mc_predict(m, va["seeds"], va["idx"], 64 if a.smoke else 1024, seed=2024, B=4)
    met_mc = C.all_metrics(mcs, mcm, va["spec"].cpu().numpy(), va["map"].cpu().numpy(), ref)
    np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=ev["pred_spec"], val_map=ev["pred_map"], val_spec_mc1024=mcs, val_map_mc1024=mcm)
    g = np.asarray(state["gn"], dtype=np.float64); np.save(os.path.join(out, "gradnorms.npy"), g)
    from lyapunov import ftle
    lg = ftle(m, va)
    fin = dict(name=a.name, args=vars(a), steps=state["step"], best_step=state["best_step"], minutes=state["elapsed"] / 60,
               sec_per_step=float(np.median(state["t_step"])) if state["t_step"] else None, val=met, val_mc1024=met_mc,
               grad=C.grad_stats(g[:, 1]), chaos=float(lg[-1]), skipped=state["skipped"], fid_init=state.get("fid_init"),
               fid_final=fidelity(br, m, va, n=min(10, va["seeds"].shape[0]), shots=64 if a.smoke else 4096),
               peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
               learned={k: v for k, v in m.summary().items() if isinstance(v, float)})
    C.jdump(fin, os.path.join(out, "final.json"))
    log(f"[{a.name}] FINAL best {state['best_step']}/{state['step']}: VAL spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} (MC1024 {met_mc['map_rmse']:.4f}) "
        f"| fidelity map gap init {fin['fid_init']['map_gap']:.4f} final {fin['fid_final']['map_gap']:.4f} | grad median {fin['grad']['median']:.3g} "
        f">1e3 {100 * fin['grad']['frac_gt_1e3']:.1f}% | chaos {fin['chaos']:.2f} | {fin['sec_per_step']:.2f}s/step | peak mem {fin['peak_mem_gb']}")


if __name__ == "__main__":
    main()
