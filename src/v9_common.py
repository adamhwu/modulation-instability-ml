"""v9 shared code: caches of v7/v8/v9 physics runs for the bridge heads, the offset-aligned metric,
and one metrics function used for every model.

Offset-aligned RMSE (brief): per case, the shift d in [-1.5, 1.5] px (grid 0.05 px) that minimises the
squared error between the PREDICTED mean spectrum moved by d pixels and the measured mean spectrum;
the same d is applied to the predicted spectrum and to the predicted map (both axes; the map is shifted
as a correlation matrix, W R W^T renormalised to unit diagonal, so it stays valid).  Same procedure
for every model.  It uses the measured spectrum of the case, so it is a diagnostic number.
"""
import os, sys, json, math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v6_common as C6
import v7_common as C7
from v5_common import DEV, ROOT

V9 = os.path.join(ROOT, "results_v9"); V7 = C7.V7; CK7 = C7.CK7
for _d in (V9, os.path.join(V9, "queue"), os.path.join(V9, "logs"), os.path.join(V9, "final"), os.path.join(V9, "bridge")):
    os.makedirs(_d, exist_ok=True)
OFF = C7.OFF
P = 82
SHIFTS = np.round(np.arange(-1.5, 1.5001, 0.05), 2)


def _wmat(d):
    """Interpolation matrix W (82, 82): (W s)[i] = s(i - d), linear, edges clamped."""
    x = np.clip(np.arange(P) - d, 0, P - 1)
    i0 = np.clip(np.floor(x).astype(int), 0, P - 2); f = x - i0
    W = np.zeros((P, P)); W[np.arange(P), i0] = 1 - f; W[np.arange(P), i0 + 1] += f
    return W


WM = np.stack([_wmat(d) for d in SHIFTS])                      # (61, 82, 82)


def align(ps, pm, spec_meas):
    """Offset-aligned predictions.  ps (n,82), pm (n,82,82) in (r+1)/2 units, spec_meas (n,82).
    Returns aligned spectrum, aligned map, fitted shifts (px)."""
    ps = np.asarray(ps, dtype=np.float64); pm = np.asarray(pm, dtype=np.float64); sm = np.asarray(spec_meas, dtype=np.float64)
    cand = np.einsum("dij,nj->ndi", WM, ps)                                     # (n, 61, 82)
    k = ((cand - sm[:, None, :]) ** 2).sum(-1).argmin(1)
    W = WM[k]                                                                   # (n, 82, 82)
    R = W @ (2 * pm - 1) @ W.transpose(0, 2, 1)
    dg = np.sqrt(np.clip(np.einsum("nii->ni", R), 1e-9, None))
    R = R / (dg[:, :, None] * dg[:, None, :])
    return cand[np.arange(len(ps)), k], (R + 1) / 2, SHIFTS[k]


def pattern(pm, tm, mu):
    A = (np.asarray(pm, dtype=np.float64) - mu)[:, OFF]; B = (np.asarray(tm, dtype=np.float64) - mu)[:, OFF]
    return float((A * B).sum() / math.sqrt(max((A * A).sum() * (B * B).sum(), 1e-300)))


def per_case_all(ps, pm, tgt, mean):
    """Per-case statistics, raw and offset-aligned (keys prefixed 'al_')."""
    ps = np.asarray(ps, dtype=np.float32); pm = np.asarray(pm, dtype=np.float32)
    pc = C.per_case(ps, pm, tgt["spec"], tgt["map"], mean["spec"], mean["map"])
    a_s, a_m, sh = align(ps, pm, tgt["spec"])
    pa = C.per_case(a_s.astype(np.float32), a_m.astype(np.float32), tgt["spec"], tgt["map"], mean["spec"], mean["map"])
    pc.update({"al_" + k: v for k, v in pa.items()}); pc["shift"] = sh
    return pc


def summarize_all(pc, sel=None):
    m = C.summarize(pc, sel)
    al = C.summarize({k[3:]: v for k, v in pc.items() if k.startswith("al_")}, sel)
    m.update(al_spec_rmse=al["spec_rmse"], al_map_rmse=al["map_rmse"], al_map_skill=al["map_skill"], al_map_vrmse=al["map_vrmse"],
             shift_rms=float(np.sqrt(np.mean((pc["shift"] if sel is None else pc["shift"][sel]) ** 2))))
    return m


def metrics(ps, pm, tgt, mean):
    """tgt: dict of numpy arrays (spec, map).  Returns the summary incl. aligned numbers and pattern correlation."""
    pc = per_case_all(ps, pm, tgt, mean)
    m = summarize_all(pc); m["pattern_corr"] = pattern(pm, tgt["map"], np.asarray(mean["map"], dtype=np.float64))
    return m, pc


def add_train6k(D, n_total=5970, seed=9):
    """OPTIONAL 10% variant: the 2,989 training cases plus further usable pool cases (non-band, not val,
    not test, not band set) up to 5,970 = 10% of the 59,700-case pool.  The first 2,989 are the protocol set."""
    import v8_common as C8
    pidx = np.asarray(D.pool["idx"])[C8.usable_pool(D)]
    cand = np.setdiff1d(pidx, np.concatenate([D.idx["train"], D.idx["val_nb"]]))
    extra = np.random.default_rng(seed).choice(cand, n_total - len(D.idx["train"]), replace=False)
    D.idx["train6k"] = np.concatenate([D.idx["train"], np.sort(extra)])
    return D


# ------------------------------------------------------------------ physics runs (v7 / v8 / v9 format)
def load_run(name, D):
    import train_v7 as T7
    fin = json.load(open(os.path.join(V7, "runs", name, "final.json"), encoding="utf-8"))
    ck = torch.load(os.path.join(CK7, f"{name}_best.pt"), map_location=DEV, weights_only=False)
    model = T7.build(fin["args"], D); model.load_state_dict(ck["model"]); model.eval()
    return model, fin


def predict_run(model, seeds, idx, shots, seed):
    if model.latent_on:
        return C7.predict_prior(model, seeds, idx, shots, seed)
    return C7.predict(model, seeds, idx, shots, seed)


def cpath(name, split):
    """Cache file of a physics run.  v6 runs keep their v6 names; v7/v8/v9 runs get the prefix r7_ (v6 already has a J_s0)."""
    return C6.cache_path(name if name in ("P_s0", "P_s1", "P_s2") else "r7_" + name, split)


def load_cache(name, split):
    z = np.load(cpath(name, split))
    return dict(spec=z["spec"], map=z["map"], idx=z["idx"])


def cache_run(name, D, splits=("train", "val_nb", "test", "band")):
    """Physics statistics (1,024 shots, the v6 noise seeds) for the bridge heads.  Inputs only, no labels."""
    model = None
    for split in splits:
        p = cpath(name, split)
        if os.path.exists(p):
            continue
        if model is None:
            model, _ = load_run(name, D)
        inp = D.torch_inputs(split)
        ps, pm = predict_run(model, inp["seeds"], inp["idx"], C6.SHOTS, C6.NOISE[split])
        tmp = p + ".tmp.npz"
        np.savez(tmp, spec=ps.astype(np.float32), map=pm.astype(np.float32), idx=D.idx[split]); os.replace(tmp, p)
        print(f"[cache {name}] {split}: {len(D.idx[split])} cases", flush=True)


if __name__ == "__main__":
    D = add_train6k(C.V5Data())
    spl = ("train6k",) if "--train6k" in sys.argv else (("train", "val_nb") if "--trainval" in sys.argv else ("train", "val_nb", "test", "band"))
    for n in [a for a in sys.argv[1:] if not a.startswith("--")]:
        cache_run(n, D, splits=spl)
