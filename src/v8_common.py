"""v8 shared code: root-cause diagnostics for the physics model's seed-specific map pattern.

Everything here uses the non-band measurement pool (test and band-set cases excluded) and the 70
non-band val cases.  No test / band labels are read anywhere in v8.
"""
import os, sys, math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
from v5_common import DEV, ROOT
from physics import C_NM_PS

V8 = os.path.join(ROOT, "results_v8")
for _d in (V8, os.path.join(V8, "queue"), os.path.join(V8, "logs"), os.path.join(V8, "runs"), os.path.join(V8, "checkpoints")):
    os.makedirs(_d, exist_ok=True)
OFF = C7.OFF
LAM_P = 1556.8
HARM = [(1, 0), (0, 1), (1, -1), (1, 1), (2, 0), (0, 2), (2, -1), (1, -2), (2, 1), (1, 2), (2, -2), (2, 2)]


def omega(lam):
    """Angular frequency offset from the pump, rad/ps."""
    return 2 * math.pi * (C_NM_PS / np.asarray(lam, dtype=np.float64) - C_NM_PS / LAM_P)


def usable_pool(D):
    """Rows of the pool that are non-band and in neither the test nor the band set."""
    pidx = np.asarray(D.pool["idx"])
    ok = ~D.is_band[pidx] & ~np.isin(pidx, np.concatenate([D.idx["test"], D.idx["band"]]))
    return np.nonzero(ok)[0]


def build_groups(D, n_groups=60, tol=0.1, n_min=60, n_max=120, min_sep=0.6, seed=11):
    """Groups of usable pool cases with both seeds within `tol` nm of an anchor (no case in two groups)."""
    rows = usable_pool(D)
    sd = np.asarray(D.pool["seeds"])[rows]; pidx = np.asarray(D.pool["idx"])[rows]
    rng = np.random.default_rng(seed)
    used = np.zeros(len(sd), bool)
    groups = []
    for a in rng.permutation(len(sd)):
        if len(groups) >= n_groups:
            break
        if used[a] or abs(sd[a, 0] - sd[a, 1]) < min_sep:
            continue
        near = np.nonzero((np.abs(sd[:, 0] - sd[a, 0]) < tol) & (np.abs(sd[:, 1] - sd[a, 1]) < tol) & ~used)[0]
        if len(near) < n_min:
            continue
        near = np.sort(rng.permutation(near)[:n_max])
        used[near] = True
        groups.append(dict(rows=rows[near], idx=pidx[near], seeds=sd[near], anchor=sd[a, :2].astype(np.float64)))
    return groups


def group_maps(D, g):
    """Measured maps of a group in (r + 1) / 2 units, float32 (n, 82, 82)."""
    return (np.asarray(D.pool["r"][g["rows"]], dtype=np.float32) + 1) / 2


def design(ph, sign=1.0):
    """Real design matrix [1, cos(m p1 + n p2), sin(m p1 + n p2) for (m, n) in HARM] -> (n, 1 + 2 len(HARM))."""
    cols = [np.ones(len(ph))]
    for m, n in HARM:
        a = sign * (m * ph[:, 0] + n * ph[:, 1])
        cols += [np.cos(a), np.sin(a)]
    return np.stack(cols, 1)


def harmonic_fit(ph, maps):
    """Least squares per pixel.  Returns a0 (82,82) and Z (H,82,82) complex with
    map = a0 + sum_h Re(Z_h exp(i (m p1 + n p2))) + residual; resid_var (82,82)."""
    X = design(ph)
    Y = maps.reshape(len(maps), -1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ coef
    Z = coef[1::2] - 1j * coef[2::2]
    sh = maps.shape[1:]
    return coef[0].reshape(sh), Z.reshape((len(HARM),) + sh), res.var(0, ddof=X.shape[1]).reshape(sh)


def pcorr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel(); b = np.asarray(b, dtype=np.float64).ravel()
    return float((a * b).sum() / math.sqrt(max((a * a).sum() * (b * b).sum(), 1e-300)))


def decomp(pm, dm, mu):
    """Size and pattern of the seed-specific part (map - train mean), off-diagonal, pooled over cases."""
    P = (np.asarray(pm, dtype=np.float64) - mu)[:, OFF]; Dd = (np.asarray(dm, dtype=np.float64) - mu)[:, OFF]
    a = math.sqrt((P ** 2).sum() / (Dd ** 2).sum()); c = pcorr(P, Dd)
    return dict(size=a, corr=c, offdiag_skill=2 * a * c - a * a)


# ------------------------------------------------------------------ model variants (step 6)
VARIANTS = ("base", "plain", "no_branch", "no_filters", "no_disp", "no_gates")


def apply_variant(model, variant):
    """Zero groups of learned corrections of the BASE in place (all are zero-initialised = identity)."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            k = n.split(".")[-1]
            if variant in ("plain", "no_branch") and k in ("bW2", "bb2"):
                p.zero_()
            if variant in ("plain", "no_filters") and k in ("c_wr", "c_wi", "c_rho"):
                p.zero_()
            if variant in ("plain", "no_disp") and k in ("disp_corr", "gamma_corr") and n.startswith("psets."):
                p.zero_()
            if variant in ("plain", "no_gates") and k == "gate_theta":
                p.fill_(-30.0)
    return model


def build(D, variant="base", cond=None):
    m = C7.build_v7(D, cond=cond, latent=True)          # latent=True only so that a global noise offset z can be passed
    apply_variant(m, variant); m.eval()
    return m


def predict(model, seeds, idx, shots, seed, noise_db=0.0, B=8):
    """seeds (n,4), idx (n,) numpy or tensors -> (spec, map) numpy.  noise_db: global input-noise offset."""
    sd = torch.as_tensor(np.asarray(seeds), dtype=torch.float32, device=DEV) if not torch.is_tensor(seeds) else seeds
    ix = torch.as_tensor(np.asarray(idx), dtype=torch.float32, device=DEV) if not torch.is_tensor(idx) else idx
    z = torch.zeros(sd.shape[0], 4, device=DEV); z[:, 2] = noise_db
    return C7.predict(model, sd, ix, shots, seed, B=B, z=z)
