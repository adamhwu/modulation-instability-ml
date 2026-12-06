"""v14 common: the CLEAN track (no case index or time anywhere; absolute phases for every model).

Data (real, labelled): 2-seed = the bridge's 2,989 non-band training cases (+ the 70 non-band val cases for
selection); 4-seed = 2,989 random cases of the v13 S5 fit set (rng 1401) (+ 70 random val cases from the S5
early-stop set, rng 1402).  2 x 2,989 = 5,978.  Held out, each scored ONCE at the end: P3k (2-seed, 3,000),
P3k4 (4-seed, 3,000); the band set (1,000) is secondary.
Physics: the v9 W_s0 / L1_s0 networks with every drift spline (pump power and detector gain, coarse and fine) held at
its training average: the B-spline basis rows over case index are replaced by their mean over the 2,989 training
indices, i.e. the spline's log-value is averaged over the training cases.  The case index then has no effect.
Synthetic seeds: wavelengths uniform over the sampled range (the experiment's own design, checked: flat histogram),
85% drawn inside the non-band region (both seeds <= 1555.55 nm), 15% with at least one seed in the band region;
phases uniform on [0, 2 pi).
Metric: C1 (v13).  Phase as error / 360 deg (v13 ASSUMPTIONS 196b), stored directly here (key C1); / 180 deg as C1_180.
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V

ROOT = V.ROOT
V14 = os.path.join(ROOT, "results_v14")
CA14 = r"C:\Users\areeb\ml4sci_data\v14_cache"
for _d in (V14, CA14):
    os.makedirs(_d, exist_ok=True)
SETS4 = os.path.join(V14, "sets4_v14.npz")
BAND_NM = 1555.55
PAPER2 = dict(T1=4.1, T2=8.1, T3=4.0, T4=0.9, T5=4.9, T6=7.3)
PAPER4 = dict(T1=2.6, T2=7.6, T3=3.9, T4=0.8, T5=15.4, T6=24.2)
jdump = V.jdump


# ------------------------------------------------------------------------------------------------ clean physics
def clean_physics(run, D):
    """Load a v9 physics run with every index-dependent spline held at its average over the training cases."""
    import torch
    import v9_common as C9
    from physics import bspline_basis
    model, fin = C9.load_run(run, D)
    base = model.base
    tr = np.asarray(D.idx["train"], dtype=np.float64)
    Bc = bspline_basis(tr, base.cfg.n_gain_knots, base._gain_lo, base._gain_hi).mean(0)
    Bc_t = torch.as_tensor(Bc, dtype=base.rdtype, device=base.gain_coef.device)
    base._Bidx = lambda idx: Bc_t[None].expand(len(idx), -1)
    if getattr(model, "fine_p", None) is not None:
        Bf = bspline_basis(tr, model.fine_p.shape[0], 0.0, 60000.0).mean(0)
        Bf_t = torch.as_tensor(Bf, dtype=model.fine_p.dtype, device=model.fine_p.device)
        model._bfine = lambda idx: Bf_t[None].expand(len(idx), -1)
    return model, fin


def phys_path(run, split):
    return os.path.join(CA14, f"clean_{run}_{split}.npz")


def load_phys(run, split):
    z = np.load(phys_path(run, split))
    out = {k: z[k] for k in z.files}
    z.close()
    return out


# ------------------------------------------------------------------------------------------------ synthetic seeds
def syn_seeds(n, seed, lam_min, lam_max, band_frac=0.15):
    """(n,4) raw seeds (l1, l2, p1, p2), unordered like the data."""
    rng = np.random.default_rng(seed)
    n_band = int(round(band_frac * n)); out = []
    for want_band, m in ((False, n - n_band), (True, n_band)):
        got = []
        while sum(len(g) for g in got) < m:
            lam = rng.uniform(lam_min, lam_max, (4 * m + 16, 2))
            isb = lam.max(1) > BAND_NM
            got.append(lam[isb == want_band])
        out.append(np.concatenate(got)[:m])
    lam = np.concatenate(out)
    lam = lam[rng.permutation(n)]
    ph = rng.uniform(0, 2 * np.pi, (n, 2))
    return np.concatenate([lam, ph], 1)


# ------------------------------------------------------------------------------------------------ 4-seed sets
def sets4():
    import v13_s5 as S5
    if not os.path.exists(SETS4):
        s = np.load(S5.SETS)
        tr4 = np.sort(np.random.default_rng(1401).choice(s["fit"], 2989, replace=False))
        va4 = np.sort(np.random.default_rng(1402).choice(s["es"], 70, replace=False))
        np.savez(SETS4, train4=tr4, val4=va4)
    z = np.load(SETS4)
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ seed encodings
def enc2(D, seeds):
    """2-seed clean input: ranked wavelengths (min-max over the sampled range) + sin, cos of each ABSOLUTE phase."""
    c = V.canon(seeds)
    lam = (c[:, :2] - D.K["lam_min"]) / (D.K["lam_max"] - D.K["lam_min"])
    return np.concatenate([lam, np.sin(c[:, 2:]), np.cos(c[:, 2:])], 1)


def enc4(K, seeds):
    sd = np.asarray(seeds, dtype=np.float64)
    o = np.argsort(sd[:, :4], 1)
    lam = (np.take_along_axis(sd[:, :4], o, 1) - K["lam_min"]) / (K["lam_max"] - K["lam_min"])
    ph = np.take_along_axis(sd[:, 4:8], o, 1)
    return np.concatenate([lam, np.sin(ph), np.cos(ph)], 1)


def seed_out(seeds, K, ns):
    """Clean seed targets: ranked lam (ns) + sin/cos of each absolute phase (2 ns) + sin/cos of each pairwise
    difference (paper order, 2 x npairs).  Returns (n, d) float64."""
    import itertools
    sd = np.asarray(seeds, dtype=np.float64)
    o = np.argsort(sd[:, :ns], 1)
    lam = (np.take_along_axis(sd[:, :ns], o, 1) - K["lam_min"]) / (K["lam_max"] - K["lam_min"])
    ph = np.take_along_axis(sd[:, ns:2 * ns], o, 1)
    pairs = list(itertools.combinations(range(ns), 2))
    dp = np.stack([ph[:, j] - ph[:, i] for i, j in pairs], 1)
    return np.concatenate([lam, np.sin(ph), np.cos(ph), np.sin(dp), np.cos(dp)], 1)


def seed_decode(y, ns, mode):
    """-> lam (n, ns), dphi (n, npairs) radians.  mode 'diff' = direct pairwise outputs, 'abs' = from the absolute
    phase outputs."""
    import itertools
    y = np.asarray(y, dtype=np.float64)
    pairs = list(itertools.combinations(range(ns), 2)); npr = len(pairs)
    lam = y[:, :ns]
    ph = np.arctan2(y[:, ns:2 * ns], y[:, 2 * ns:3 * ns])
    if mode == "abs":
        dphi = np.stack([ph[:, j] - ph[:, i] for i, j in pairs], 1)
    else:
        o = 3 * ns
        dphi = np.arctan2(y[:, o:o + npr], y[:, o + npr:o + 2 * npr])
    return lam, V.wrap(dphi)


# ------------------------------------------------------------------------------------------------ metrics (C1 etc.)
def pc_seeds(lam_p, dphi_p, lam_t, dphi_t, range_nm):
    """Per-case: wavelength |e| (normalised, mean over seeds), pm; phase |e| / 2 pi (C1, = / 360 deg), / pi (C1_180), deg."""
    el = np.asarray(lam_p) - np.asarray(lam_t); ep = V.wrap(np.asarray(dphi_p) - np.asarray(dphi_t))
    if ep.ndim == 1:
        ep = ep[:, None]
    L = dict(C1=np.abs(el).mean(1), C0=(el ** 2).mean(1), PMabs=np.abs(el).mean(1) * range_nm * 1000)
    P = dict(C1=np.abs(ep).mean(1) / (2 * np.pi), C1_180=np.abs(ep).mean(1) / np.pi, DEGabs=np.degrees(np.abs(ep)).mean(1))
    return L, P


def lam_true(K, seeds, ns):
    return seed_out(seeds, K, ns)[:, :ns]


def dphi_true(seeds, ns):
    import itertools
    sd = np.asarray(seeds, dtype=np.float64)
    o = np.argsort(sd[:, :ns], 1); ph = np.take_along_axis(sd[:, ns:2 * ns], o, 1)
    return V.wrap(np.stack([ph[:, j] - ph[:, i] for i, j in itertools.combinations(range(ns), 2)], 1))


def summ(pc):
    return {k: float(np.sqrt(v.mean())) if k == "C0" else float(v.mean()) for k, v in pc.items()}


def boot(v, n_boot=1000, seed=0):
    v = np.asarray(v); rs = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    st = v[rs].mean(1)
    return [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]


def pboot(a, b, n_boot=1000, seed=0):
    a, b = np.asarray(a), np.asarray(b); rs = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    d = a[rs].mean(1) - b[rs].mean(1)
    return dict(diff=float(a.mean() - b.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
