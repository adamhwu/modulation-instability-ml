"""v11 shared helpers: spectrum metrics (raw, offset-aligned, per region, gap closed), oracle per-case fits.

Regions: 8 pixel bands (np.array_split of the 82 detector pixels, pixel 0 = far end 1566.8 nm, pixel 81 = next to
the pump, true wavelength = labelled + 0.8 nm) plus the pump edge = pixels with true wavelength <= 1559 nm.
"""
import os, sys, json, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v9_common as C9
from v5_common import ROOT

V11 = os.path.join(ROOT, "results_v11")
P = 82
BANDS = [np.asarray(b) for b in np.array_split(np.arange(P), 8)]
_WL = None


def wl_true(D=None):
    global _WL
    if _WL is None:
        from data import Dataset
        ds = D.ds if D is not None else Dataset()
        _WL = np.asarray(ds.corr_wl, dtype=np.float64) + 0.8
    return _WL


def pump_edge(D=None):
    return np.nonzero(wl_true(D) <= 1559.0)[0]


def region_names(D=None):
    w = wl_true(D)
    return [f"{w[b[-1]]:.1f}-{w[b[0]]:.1f}" for b in BANDS] + ["pump edge <=1559"]


def shift_cands(ps):
    """All candidate shifted versions of the predictions: (n, 61, 82)."""
    return np.einsum("dij,nj->ndi", C9.WM, np.asarray(ps, dtype=np.float64))


def oracle_fits(ps, y):
    """Per-case oracle corrections of a predicted spectrum using the case's own measurement (diagnostic):
    best offset (|d| <= 1.5 px), best gain, best offset + gain.  Returns dict of corrected predictions + fitted values."""
    ps = np.asarray(ps, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    cand = shift_cands(ps)                                                       # (n, 61, 82)
    e = ((cand - y[:, None]) ** 2).sum(-1); k = e.argmin(1)
    al = cand[np.arange(len(ps)), k]
    g = (ps * y).sum(1) / (ps * ps).sum(1)
    gk = (cand * y[:, None]).sum(-1) / (cand * cand).sum(-1)                     # (n, 61)
    e2 = ((gk[:, :, None] * cand - y[:, None]) ** 2).sum(-1); k2 = e2.argmin(1)
    both = gk[np.arange(len(ps)), k2][:, None] * cand[np.arange(len(ps)), k2]
    return dict(offset=al, gain=g[:, None] * ps, both=both, d_offset=C9.SHIFTS[k], g_gain=g, d_both=C9.SHIFTS[k2], g_both=gk[np.arange(len(ps)), k2])


def rmse(a, b):
    return float(np.sqrt(((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2).mean()))


def spec_metrics(ps, y, D=None, sel=None):
    """Raw and offset-aligned spectrum RMSE, per region, per case."""
    ps = np.asarray(ps, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if sel is not None:
        ps, y = ps[sel], y[sel]
    o = oracle_fits(ps, y)
    se = (ps - y) ** 2
    regs = [float(np.sqrt(se[:, b].mean())) for b in BANDS] + [float(np.sqrt(se[:, pump_edge(D)].mean()))]
    return dict(spec_rmse=float(np.sqrt(se.mean())), al_spec_rmse=rmse(o["offset"], y), gain_spec_rmse=rmse(o["gain"], y), both_spec_rmse=rmse(o["both"], y),
                region_rmse=regs, per_pixel_mse=se.mean(0).tolist(), n=int(len(y))), se.mean(1)


def gap_closed(model, baseline, floor):
    return float((baseline ** 2 - model ** 2) / (baseline ** 2 - floor ** 2))


def boot_ci(case_mse, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(case_mse)
    v = np.sqrt(case_mse[rng.integers(0, n, (n_boot, n))].mean(1))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def paired_ci(mse_a, mse_b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(mse_a); r = rng.integers(0, n, (n_boot, n))
    d = np.sqrt(mse_a[r].mean(1)) - np.sqrt(mse_b[r].mean(1))
    return dict(diff=float(np.sqrt(mse_a.mean()) - np.sqrt(mse_b.mean())), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
