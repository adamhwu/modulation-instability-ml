"""v4 shared helpers: paths, metrics, full training set, model loaders, general DEL residual.

Metrics (every model, val now, test once at the end):
  * RMSE (paper units: spectra on the global train-max scale, maps rescaled (r+1)/2), global over
    all cases and pixels, exactly as in v2/v3.
  * VRMSE (The Well): per case sqrt(mean((p-t)^2) / (mean((t-mean t)^2) + 1e-7)), then the mean
    over cases.  Maps: off-diagonal pixels with |i-j| > 4 only.
  * Skill vs the train-mean predictor: 1 - (RMSE / RMSE_mean)^2, RMSE_mean on the same split,
    train mean = mean of the 300 standard training cases.
  * Map validity: fraction of predicted maps whose symmetrised r = 2m-1 has min eigenvalue
    >= -1e-3 (data maps: min eigenvalue ~3e-4, all valid).
"""
import os, sys, json, math, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset, H5_PATH
from train import draw_xi, DEV, atomic_save, Logger, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results_v2"); V3 = os.path.join(ROOT, "results_v3"); V4 = os.path.join(ROOT, "results_v4")
CK4 = os.path.join(V4, "checkpoints")
for _d in (V4, CK4):
    os.makedirs(_d, exist_ok=True)
DATA_DIR = os.path.dirname(H5_PATH)                       # outside OneDrive (large caches)
FULL_MAPS = os.path.join(DATA_DIR, "full_pool_maps_f32.npy")
FULL_IDX = os.path.join(DATA_DIR, "full_pool_idx.npy")
GP0_REF = json.load(open(os.path.join(V2, "A_fix", "learned_params.json")))["gP0"]
GP0_PRIOR_SIGMA = 0.05
OFF_BAND = 4
EIG_TOL = 1e-3


# ----------------------------------------------------------------------------- metrics
def offdiag_mask(P=82, band=OFF_BAND):
    i = np.arange(P)
    return np.abs(i[:, None] - i[None, :]) > band


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def min_eigs(maps01):
    m = _np(maps01).astype(np.float64)
    r = 2 * m - 1
    r = 0.5 * (r + np.swapaxes(r, 1, 2))
    return np.linalg.eigvalsh(r)[:, 0]


def vrmse(p, t, mask=None):
    p, t = _np(p).astype(np.float64), _np(t).astype(np.float64)
    if mask is not None:
        p, t = p[:, mask], t[:, mask]
    p = p.reshape(len(p), -1); t = t.reshape(len(t), -1)
    num = ((p - t) ** 2).mean(1)
    den = ((t - t.mean(1, keepdims=True)) ** 2).mean(1) + 1e-7
    return float(np.sqrt(num / den).mean())


def rmse_np(p, t):
    return float(np.sqrt(((_np(p).astype(np.float64) - _np(t).astype(np.float64)) ** 2).mean()))


def ref_rmse(ds, split):
    """RMSE of the train-mean predictor (300 standard train cases) on split ('val' or 'test')."""
    tr = ds.splits["train"]; s = ds.splits[split]
    return dict(spec=rmse_np(np.repeat(tr["spec"].mean(0)[None], len(s["spec"]), 0), s["spec"]),
                map=rmse_np(np.repeat(tr["map"].mean(0)[None], len(s["map"]), 0), s["map"]))


def all_metrics(pspec, pmap, tspec, tmap, ref):
    """ref = ref_rmse(ds, split).  Returns a flat dict."""
    msk = offdiag_mask(tmap.shape[-1])
    r = dict(spec_rmse=rmse_np(pspec, tspec), map_rmse=rmse_np(pmap, tmap),
             spec_vrmse=vrmse(pspec, tspec), map_vrmse=vrmse(pmap, tmap, msk),
             map_rmse_offdiag=rmse_np(_np(pmap)[:, msk], _np(tmap)[:, msk]))
    r["spec_skill"] = 1 - (r["spec_rmse"] / ref["spec"]) ** 2
    r["map_skill"] = 1 - (r["map_rmse"] / ref["map"]) ** 2
    ev = min_eigs(pmap)
    r["map_valid_frac"] = float((ev >= -EIG_TOL).mean())
    r["map_min_eig_median"] = float(np.median(ev))
    return r


def grad_stats(gn):
    g = np.asarray(gn, dtype=np.float64)
    gf = g[np.isfinite(g)]
    if len(gf) == 0:
        return dict(median=None, frac_gt_1e3=None, max=None, n=0)
    return dict(median=float(np.median(gf)), p99=float(np.percentile(gf, 99)), max=float(gf.max()),
                frac_gt_1e3=float((gf > 1e3).mean()), nonfinite=int((~np.isfinite(g)).sum()), n=int(len(g)))


# ------------------------------------------------------------------------- full pool
def build_full_pool(ds):
    """All cases not in val/test (59,700): maps cached as float32 Pearson r (outside OneDrive)."""
    if os.path.exists(FULL_MAPS) and os.path.exists(FULL_IDX):
        return
    import h5py
    d = ds.raw
    excl = np.zeros(ds.n_cases, bool); excl[d["val"]] = True; excl[d["test"]] = True
    idx = np.nonzero(~excl)[0]
    maps = np.lib.format.open_memmap(FULL_MAPS + ".tmp.npy", mode="w+", dtype=np.float32, shape=(len(idx), 82, 82))
    with h5py.File(H5_PATH, "r") as f:
        dset = f["correlation/Correlation_Map"]
        for a in range(82):
            maps[:, :, a] = dset[a, :, :][:, idx].T
    maps.flush(); del maps
    os.replace(FULL_MAPS + ".tmp.npy", FULL_MAPS)
    np.save(FULL_IDX, idx)


def full_pool(ds):
    """dict(idx, seeds, spec (normalised), map (memmap of r in [-1,1], float32))."""
    build_full_pool(ds)
    idx = np.load(FULL_IDX)
    return dict(idx=idx, seeds=ds.raw["seeds"][idx], spec=ds.raw["spec"][idx] / ds.spec_norm,
                r=np.load(FULL_MAPS, mmap_mode="r"))


# ---------------------------------------------------------------------------- models
def load_abc(name="ABC_s0", ds=None, which="best"):
    ds = ds or Dataset()
    cfgd = json.load(open(os.path.join(V2, name, "config.json")))
    m = MIModel(PhysConfig(**cfgd["cfg"]), ds.wl, "ABC", DEV)
    f = f"{name}_best.pt" if which == "best" else f"{name}.pt"
    m.load_state_dict(torch.load(os.path.join(V2, "checkpoints", f), map_location=DEV, weights_only=False)["model"])
    m.eval()
    return m, cfgd


def load_v3(name, ds=None):
    import train_v3 as T
    cfg = json.load(open(os.path.join(V3, name, "config.json")))
    ds_, m, sm, _ = T.build(cfg["mode"], cfg["k_star"], cfg["n_bins"])
    ck = torch.load(os.path.join(V3, "checkpoints", f"{name}_best.pt"), map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model"])
    if ck.get("extra") is not None:
        with torch.no_grad():
            sm.extra.copy_(ck["extra"].to(DEV))
    return m, sm, cfg


@torch.no_grad()
def mc_predict(m, seeds, idx, n_shots=1024, seed=2024, B=4):
    gen = torch.Generator().manual_seed(seed)
    xi = draw_xi(n_shots, m.cfg.N, gen)
    S, M = [], []
    for i in range(0, seeds.shape[0], B):
        o = m(seeds[i:i + B], idx[i:i + B], xi, use_ckpt=False)
        S.append(o["spec"].float().cpu()); M.append(o["map"].float().cpu())
    return torch.cat(S).numpy(), torch.cat(M).numpy()


@torch.no_grad()
def det_predict(sm, seeds, idx, B=8):
    S, M = [], []
    for i in range(0, seeds.shape[0], B):
        o = sm(seeds[i:i + B], idx[i:i + B], ckpt=False)
        S.append(o["spec"].float().cpu()); M.append(o["map"].float().cpu())
    return torch.cat(S).numpy(), torch.cat(M).numpy()


# ---------------------------------------------------------------- general DEL residual
def del_general(U, h, Kz, gref, pd, band_idx, per_layer=False):
    """Midpoint discrete-Lagrangian DEL residual with per-interval step h.

    U (n+1, B, S, N) states at boundaries (ortho freq domain, lossless frame); h (n,) step lengths
    (km); Kz (n, N) propagation constant per interval; gref (n,) reference gamma*P0 per interval
    (fixed reference, no learned Kerr scale); pd (B,) pump drift.
    L_d(a,b;h) = -Im<a,b> - h H(m),  H = -sum K|m~|^2 - (g/2) sum_t |m|^4.
    Residual at interior node k: dL/du_k^*[L_d(u_{k-1},u_k;h_{k-1}) + L_d(u_k,u_{k+1};h_k)] divided
    by the mean step (h_{k-1}+h_k)/2; normalised by |du/dz|^2 with du/dz = (u_{k+1}-u_{k-1})/(h_{k-1}+h_k).
    Returns the scalar relative residual (mean over cases) and optionally the per-node profile."""
    if not U.requires_grad:
        U = U.detach().requires_grad_(True)
    a, b = U[:-1], U[1:]
    mid = 0.5 * (a + b)
    kin = -(torch.conj(a) * b).imag.sum(-1)
    Hlin = -(Kz[:, None, None, :] * (mid.real ** 2 + mid.imag ** 2)).sum(-1)
    mt = torch.fft.ifft(mid, norm="ortho")
    g = gref[:, None] * pd[None, :]
    Hnl = -0.5 * g[:, :, None] * ((mt.real ** 2 + mt.imag ** 2) ** 2).sum(-1)
    Ld = kin - h[:, None, None] * (Hlin + Hnl)
    grad = torch.autograd.grad(Ld.sum(), U, create_graph=torch.is_grad_enabled() and U.grad_fn is not None)[0]
    hm = 0.5 * (h[:-1] + h[1:])                                               # (n-1,)
    DEL = (0.5 * grad[1:-1] / hm[:, None, None, None]).index_select(-1, band_idx)
    dU = (U[2:] - U[:-2]).index_select(-1, band_idx) / (2 * hm[:, None, None, None])
    scale = (dU.abs() ** 2).mean((0, 2, 3)).detach()                          # per case
    per_case = (DEL.abs() ** 2).mean((0, 2, 3)) / (scale + 1e-30)
    if per_layer:
        prof = ((DEL.abs() ** 2).mean((2, 3)) / (scale[None] + 1e-30)).mean(1)   # (n-1,)
        return per_case.mean(), prof
    return per_case.mean()


def del_multiscale(m, U, pd, scales=(1,), weights=None, per_layer=False, k0=0):
    """DEL at spacings s (states U[::s], step s*dz, K and gamma averaged over the s layers).
    U (K+1, B, S, N) from the standard model (uniform dz).  Returns weighted sum (and profiles)."""
    weights = weights or [0.1 / s for s in scales]
    n = U.shape[0] - 1
    Kall = m.K_eff()[k0:k0 + n]
    gall = (GP0_REF * m.att * (1 + m.Bz @ m.gamma_corr))[k0:k0 + n]
    tot, profs = 0.0, {}
    for s, w in zip(scales, weights):
        ns = n // s
        Us = U[0:ns * s + 1:s]
        Kz = Kall[:ns * s].reshape(ns, s, -1).mean(1)
        gz = gall[:ns * s].reshape(ns, s).mean(1)
        h = torch.full((ns,), s * m.dz, dtype=m.rdtype, device=U.device)
        r = del_general(Us, h, Kz, gz, pd, m.band_idx, per_layer=per_layer)
        if per_layer:
            r, p = r
            profs[s] = p.detach().cpu().numpy()
        tot = tot + w * r
        profs[f"r{s}"] = float(r.detach())
    return (tot, profs) if per_layer else (tot, profs)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)
