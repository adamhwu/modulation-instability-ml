"""v5 shared helpers: band-split data sets, metrics with per-case arrays, bootstrap intervals.

Data sets (all indices are case numbers 0..59999):
  train     2,989 cases sampled (rng 505) from the NON-BAND pool (outside the standard val/test).
  train300  the first 300 of a fixed permutation (rng 506) of those 2,989 (spare-time small-data runs).
  val_nb    the non-band part of the standard val set (70 cases) -- the ONLY set used for selection.
  test      the standard test set (200 cases; 55 of them band cases).           [locked]
  band      1,000 band cases sampled (rng 507) from the pool (outside val/test). [locked]
Band = either seed above 1555.55 nm (results_v4/extrap_split.npz).  'test' and 'band' labels are
only readable with MI_TEST_UNLOCK=1 (set by v5_final.py, once).
Spectra are normalised by the same global constant as v1-v4 (paper units).
"""
import os, sys, json, math, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C4
from v4_common import DEV, offdiag_mask, min_eigs, EIG_TOL, GP0_REF, GP0_PRIOR_SIGMA, jdump, grad_stats
from data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V5 = os.path.join(ROOT, "results_v5"); CK5 = os.path.join(V5, "checkpoints")
for _d in (V5, CK5, os.path.join(V5, "runs"), os.path.join(V5, "ref"), os.path.join(V5, "queue"), os.path.join(V5, "logs")):
    os.makedirs(_d, exist_ok=True)
SPLIT = os.path.join(ROOT, "results_v4", "extrap_split.npz")
SETS = os.path.join(V5, "sets_v5.npz")
N_TRAIN, N_BAND = 2989, 1000


class V5Data:
    def __init__(self):
        self.ds = Dataset()
        ds = self.ds
        z = np.load(SPLIT)
        held = np.zeros(ds.n_cases, bool); held[z["held_out"]] = True
        self.is_band = held
        self.thr = float(z["threshold_nm"])
        assert np.array_equal(held, ds.raw["seeds"][:, :2].max(1) > self.thr)
        pool = C4.full_pool(ds)                                   # 59,700 cases outside val/test
        self.pool = pool
        if not os.path.exists(SETS):
            pidx = pool["idx"]
            nb = pidx[~held[pidx]]; bd = pidx[held[pidx]]
            tr = np.sort(np.random.default_rng(505).choice(nb, N_TRAIN, replace=False))
            tr300 = np.sort(np.random.default_rng(506).permutation(tr)[:300])
            band = np.sort(np.random.default_rng(507).choice(bd, N_BAND, replace=False))
            np.savez(SETS, train=tr, train300=tr300, band=band)
        s = np.load(SETS)
        raw = ds.raw
        val_nb = raw["val"][~held[raw["val"]]]
        self.idx = dict(train=s["train"], train300=s["train300"], band=s["band"], val_nb=val_nb, test=raw["test"])
        assert not held[self.idx["train"]].any() and held[self.idx["band"]].all() and not held[val_nb].any()
        excl = set(raw["val"].tolist()) | set(raw["test"].tolist())
        assert not (set(self.idx["train"].tolist()) | set(self.idx["band"].tolist())) & excl
        self._pos = {int(i): j for j, i in enumerate(pool["idx"])}
        self._sel = {int(i): j for j, i in enumerate(raw["sel"])}

    def arrays(self, name):
        """-> dict(idx, seeds, spec (normalised), map in [0,1]) as numpy (float64 / float32 maps)."""
        if name in ("test", "band") and os.environ.get("MI_TEST_UNLOCK") != "1":
            raise RuntimeError(f"'{name}' labels are locked until the final evaluation")
        ds, idx = self.ds, self.idx[name]
        if name in ("val_nb", "test"):
            mp = (ds.raw["maps"][[self._sel[int(i)] for i in idx]] + 1.0) / 2.0
        else:
            pos = np.array([self._pos[int(i)] for i in idx])
            mp = (np.asarray(self.pool["r"][pos], dtype=np.float32) + 1.0) / 2.0
        return dict(idx=idx, seeds=ds.raw["seeds"][idx], spec=ds.raw["spec"][idx] / ds.spec_norm, map=mp)

    def inputs(self, name):
        """Seeds and case indices only (no labels) -- allowed for every set."""
        idx = self.idx[name]
        return dict(idx=idx, seeds=self.ds.raw["seeds"][idx])

    def torch(self, name, device=DEV):
        a = self.arrays(name)
        return {k: torch.tensor(np.asarray(v), dtype=torch.float32, device=device) for k, v in a.items()}

    def torch_inputs(self, name, device=DEV):
        a = self.inputs(name)
        return {k: torch.tensor(np.asarray(v), dtype=torch.float32, device=device) for k, v in a.items()}

    def train_mean(self, name="train"):
        a = self.arrays(name)
        return dict(spec=a["spec"].mean(0), map=a["map"].astype(np.float64).mean(0))


# --------------------------------------------------------------------------------- metrics
def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def per_case(pspec, pmap, tspec, tmap, mean_spec, mean_map):
    """Per-case sufficient statistics for every metric (so bootstrap resampling is cheap)."""
    pspec, pmap, tspec, tmap = (_np(a).astype(np.float64) for a in (pspec, pmap, tspec, tmap))
    msk = offdiag_mask(tmap.shape[-1])
    po, to = pmap[:, msk], tmap[:, msk]
    return dict(spec_mse=((pspec - tspec) ** 2).mean(1), map_mse=((pmap - tmap) ** 2).mean((1, 2)),
                map_vr=np.sqrt(((po - to) ** 2).mean(1) / (((to - to.mean(1, keepdims=True)) ** 2).mean(1) + 1e-7)),
                spec_vr=np.sqrt(((pspec - tspec) ** 2).mean(1) / (((tspec - tspec.mean(1, keepdims=True)) ** 2).mean(1) + 1e-7)),
                ref_spec_mse=((mean_spec[None] - tspec) ** 2).mean(1), ref_map_mse=((mean_map[None] - tmap) ** 2).mean((1, 2)),
                min_eig=min_eigs(pmap))


def summarize(pc, sel=None):
    g = (lambda k: pc[k] if sel is None else pc[k][sel])
    r = dict(spec_rmse=float(np.sqrt(g("spec_mse").mean())), map_rmse=float(np.sqrt(g("map_mse").mean())),
             spec_vrmse=float(g("spec_vr").mean()), map_vrmse=float(g("map_vr").mean()),
             map_valid_frac=float((g("min_eig") >= -EIG_TOL).mean()))
    r["spec_skill"] = float(1 - g("spec_mse").mean() / g("ref_spec_mse").mean())
    r["map_skill"] = float(1 - g("map_mse").mean() / g("ref_map_mse").mean())
    r["n"] = int(len(g("spec_mse")))
    return r


def bootstrap(pc, n_boot=1000, seed=0, sel=None):
    """95% percentile intervals over case resampling (same resamples for every model: seed fixed)."""
    n = len(pc["spec_mse"]) if sel is None else int(np.sum(sel) if np.asarray(sel).dtype == bool else len(sel))
    base = np.arange(len(pc["spec_mse"])) if sel is None else (np.nonzero(sel)[0] if np.asarray(sel).dtype == bool else np.asarray(sel))
    rng = np.random.default_rng(seed)
    rs = base[rng.integers(0, n, (n_boot, n))]
    out = {}
    stat = dict(spec_rmse=np.sqrt(pc["spec_mse"][rs].mean(1)), map_rmse=np.sqrt(pc["map_mse"][rs].mean(1)),
                map_vrmse=pc["map_vr"][rs].mean(1), spec_skill=1 - pc["spec_mse"][rs].mean(1) / pc["ref_spec_mse"][rs].mean(1),
                map_skill=1 - pc["map_mse"][rs].mean(1) / pc["ref_map_mse"][rs].mean(1))
    for k, v in stat.items():
        out[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


def paired_boot(pc_a, pc_b, key="map_mse", n_boot=1000, seed=0):
    """Bootstrap interval of RMSE(a) - RMSE(b) with the same resampled cases."""
    n = len(pc_a[key]); rs = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    d = np.sqrt(pc_a[key][rs].mean(1)) - np.sqrt(pc_b[key][rs].mean(1))
    return dict(diff=float(np.sqrt(pc_a[key].mean()) - np.sqrt(pc_b[key].mean())), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def mean_pc(pcs):
    """Seed-averaged per-case statistics (mean of per-case MSE over seeds of one arm)."""
    return {k: np.mean([p[k] for p in pcs], 0) for k in pcs[0]}
