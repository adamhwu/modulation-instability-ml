"""v13 common: held-out sets (P3k), label access with locks, the paper's metric conventions, bootstrap.

Sets (results_v13/sets_v13.npz, built once, fixed seeds):
  P3k       3,000 non-band pool cases never used by an earlier run: not in the 2,989 training set, val, test,
            band set, the v12 15,000-case residual pool R, the v12 predecessor set U, or v9's 5,970-case set
            (rng 1313).  Locked like test / band (labels only with MI_TEST_UNLOCK=1).
  rb_train  rebuild training set = every other non-band pool case (~40,200); rb_es = a random 5% of it for
            early stopping (rng 1314); rb_fit = the rest.
Conventions (every task, every model):
  C0  ours: pooled RMSE over every element of every case; spectra / 0.0637 (99th pct of train peaks);
      maps (rho+1)/2 over the off-diagonal pixels (i != j).  Seeds: RMSE over cases.
  C1  paper, global scaling: RMSE per case, averaged over cases; spectra scaled so the dataset's largest peak = 1;
      maps (rho+1)/2 WITH the diagonal.  Seeds (one number per case and parameter): |e|, averaged.
  C2  as C1 but dataset min -> 0, max -> 1 (spectra and maps).
  C3  (agent addition) the literal reading of the paper's map sentence "average of each pixel RMSE": per case
      mean |e| over the elements, global scaling as C1, averaged over cases.
  Seed wavelengths: error / (max - min of the sampled seed wavelengths); canonical order (lambda1 <= lambda2).
  Phase difference d_phi = phi2 - phi1 of the canonical seeds; error wrapped to (-pi, pi], / pi (= / 180 deg, read
  from SI Table S3's physical units); / 2 pi (the brief's fallback) is kept as the extra key P2.
  Extra phase reading (agent addition): RMSE of the [0,1]-normalised sine and cosine of d_phi (the paper's
  network outputs).
"""
import os, sys, json, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V13 = os.path.join(ROOT, "results_v13")
CA13 = os.path.join(V13, "cache")
SETS13 = os.path.join(V13, "sets_v13.npz")
for _d in (V13, CA13):
    os.makedirs(_d, exist_ok=True)
LOCKED = ("test", "band", "P3k")
CONV = ("C0", "C1", "C2", "C3")


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)
    os.replace(tmp, path)


def canon(sd):
    """(n,4) seeds (l1, l2, p1, p2) -> ranked by wavelength (the paper's order); phases follow their seed."""
    sd = np.asarray(sd, dtype=np.float64); out = sd.copy(); sw = sd[:, 0] > sd[:, 1]
    out[sw, 0], out[sw, 1], out[sw, 2], out[sw, 3] = sd[sw, 1], sd[sw, 0], sd[sw, 3], sd[sw, 2]
    return out


def wrap(x):
    return (np.asarray(x, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def get_data():
    """V5Data + v9 train6k + the v13 sets and scale constants."""
    import v5_common as C
    import v9_common as C9
    D = C9.add_train6k(C.V5Data())
    if not os.path.exists(SETS13):
        build_sets(D)
    s = np.load(SETS13)
    for k in ("P3k", "rb_train", "rb_fit", "rb_es"):
        D.idx[k] = s[k]
    D.K = {k: float(s[k]) for k in ("spec_gmax", "spec_gmin", "map_min", "map_max", "lam_min", "lam_max")}
    D.K["spec_norm"] = float(D.ds.spec_norm)
    return D


def build_sets(D):
    ds = D.ds; held = D.is_band
    S12 = dict(np.load(os.path.join(ROOT, "results_v12", "cache", "sets.npz")))
    pidx = np.asarray(D.pool["idx"]); nb = pidx[~held[pidx]]
    excl = np.concatenate([D.idx["train"], ds.raw["val"], ds.raw["test"], D.idx["band"], S12["R"], S12["U"], D.idx["train6k"]])
    cand = np.setdiff1d(nb, excl)
    P3k = np.sort(np.random.default_rng(1313).choice(cand, 3000, replace=False))
    rb = np.setdiff1d(nb, P3k)
    perm = np.random.default_rng(1314).permutation(rb)
    n_es = int(round(0.05 * len(rb)))
    rb_es, rb_fit = np.sort(perm[:n_es]), np.sort(perm[n_es:])
    raw = np.asarray(ds.raw["spec"])
    r = D.pool["r"]; mn, mx = 1.0, -1.0
    for a in range(0, r.shape[0], 4000):
        blk = np.asarray(r[a:a + 4000]); mn = min(mn, float(blk.min())); mx = max(mx, float(blk.max()))
    vt = np.asarray(ds.raw["maps"]); mn = min(mn, float(vt.min())); mx = max(mx, float(vt.max()))
    sd = np.asarray(ds.raw["seeds"])
    np.savez(SETS13, P3k=P3k, rb_train=rb, rb_fit=rb_fit, rb_es=rb_es, n_candidates=len(cand),
             spec_gmax=raw.max(), spec_gmin=raw.min(), map_min=(mn + 1) / 2, map_max=(mx + 1) / 2,
             lam_min=sd[:, :2].min(), lam_max=sd[:, :2].max())
    print(f"sets: P3k {len(P3k)} from {len(cand)} candidates; rebuild {len(rb)} (fit {len(rb_fit)}, early stop {len(rb_es)}); "
          f"map (rho+1)/2 range [{(mn + 1) / 2:.4f}, {(mx + 1) / 2:.4f}]", flush=True)


def _check_lock(D, idx):
    if os.environ.get("MI_TEST_UNLOCK") == "1":
        return
    idx = np.asarray(idx)
    for nm in LOCKED:
        if np.isin(idx, D.idx[nm]).any():
            raise RuntimeError(f"labels of '{nm}' cases are locked until the final evaluation")


def labels(D, idx, maps=True):
    """Measured labels of any cases: spec (ours units), map full (n,82,82) (rho+1)/2 float32, seeds (raw)."""
    idx = np.asarray(idx)
    _check_lock(D, idx)
    ds = D.ds
    out = dict(idx=idx, seeds=np.asarray(ds.raw["seeds"][idx], dtype=np.float64),
               spec=np.asarray(ds.raw["spec"][idx], dtype=np.float64) / ds.spec_norm)
    if maps:
        mp = np.empty((len(idx), 82, 82), np.float32)
        inpool = np.array([int(i) in D._pos for i in idx])
        if inpool.any():
            pos = np.array([D._pos[int(i)] for i in idx[inpool]])
            o = np.argsort(pos); blk = np.empty((len(pos), 82, 82), np.float32)
            for a in range(0, len(pos), 4000):
                sl = o[a:a + 4000]; blk[sl] = np.asarray(D.pool["r"][pos[sl]], dtype=np.float32)
            mp[inpool] = blk
        if (~inpool).any():
            mp[~inpool] = np.asarray(ds.raw["maps"][[D._sel[int(i)] for i in idx[~inpool]]], dtype=np.float32)
        mp += 1.0; mp /= 2.0                                               # in place (40k maps = 1.1 GB)
        out["map"] = mp
    return out


def seed_targets(D, seeds):
    """Canonical normalised targets: lam (n,2) in [0,1] over the sampled range, dphi (n,) radians."""
    c = canon(seeds)
    lam = (c[:, :2] - D.K["lam_min"]) / (D.K["lam_max"] - D.K["lam_min"])
    return lam, wrap(c[:, 3] - c[:, 2])


# ----------------------------------------------------------------------------------------- conventions
OFFD = ~np.eye(82, dtype=bool)


def factors(D):
    K = D.K
    return dict(f1=K["spec_norm"] / K["spec_gmax"], f2=K["spec_norm"] / (K["spec_gmax"] - K["spec_gmin"]),
                fm2=1.0 / (K["map_max"] - K["map_min"]))


def pc_spec(D, pred, true):
    f = factors(D); e = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    mse = (e ** 2).mean(1)
    return dict(C0=mse, C1=np.sqrt(mse) * f["f1"], C2=np.sqrt(mse) * f["f2"], C3=np.abs(e).mean(1) * f["f1"])


def pc_map(D, pred, true, chunk=2000):
    f = factors(D); n = len(pred)
    out = {k: np.empty(n) for k in CONV}
    for a in range(0, n, chunk):
        e = np.asarray(pred[a:a + chunk], dtype=np.float64) - np.asarray(true[a:a + chunk], dtype=np.float64)
        e2 = e ** 2
        out["C0"][a:a + chunk] = e2[:, OFFD].mean(1)
        full = np.sqrt(e2.mean((1, 2)))
        out["C1"][a:a + chunk] = full; out["C2"][a:a + chunk] = full * f["fm2"]
        out["C3"][a:a + chunk] = np.abs(e).mean((1, 2))
    return out


def pc_lam(pred, true, range_nm=None):
    """pred, true (n,2) normalised wavelengths.  Per parameter and their mean; PM = error in pm (RMS)."""
    e = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    out = {}
    for j, nm in ((0, "l1"), (1, "l2")):
        out[f"C0_{nm}"] = e[:, j] ** 2
        if range_nm is not None:
            out[f"PM_{nm}"] = (e[:, j] * range_nm * 1000) ** 2
        for c in ("C1", "C2", "C3"):
            out[f"{c}_{nm}"] = np.abs(e[:, j])
    return out


PHI_NORM = np.pi          # SI Table S3: 7.3% <-> 13.1 deg, 24.2% <-> 43.5 deg, 3.1% <-> 5.6 deg, 8.6% <-> 15.5 deg: % = deg / 180


def pc_phi(pred, true):
    """pred, true (n,) radians (phase difference).  Error wrapped to (-pi, pi], / pi (the paper's normalisation,
    from its physical-unit table); DEG = error in degrees; P2 = / 2 pi (the brief's fallback); SC = [0,1] sin/cos."""
    w = wrap(np.asarray(pred) - np.asarray(true)); e = w / PHI_NORM
    s = (np.sin(pred) - np.sin(true)) / 2; c = (np.cos(pred) - np.cos(true)) / 2          # [0,1]-normalised sin / cos
    out = dict(C0=e ** 2, C1=np.abs(e), C2=np.abs(e), C3=np.abs(e), SC=(s ** 2 + c ** 2) / 2,
               DEG=np.degrees(w) ** 2, P2=(w / (2 * np.pi)) ** 2)
    return out


RMS_KEYS = ("C0", "SC", "DEG", "P2", "PM")      # stored as per-case squares -> root of the mean


def summarize(pc):
    """Per-case statistics -> one number per convention (C0 / SC are mean squares -> sqrt; others means)."""
    r = {}
    for k, v in pc.items():
        base = k.split("_")[0]
        r[k] = float(np.sqrt(v.mean())) if base in RMS_KEYS else float(v.mean())
    for c in CONV + ("PM",):                                          # wavelength: mean of the two seeds
        if f"{c}_l1" in pc and f"{c}_l2" in pc:
            r[c] = 0.5 * (r[f"{c}_l1"] + r[f"{c}_l2"])
    return r


def _stat(v, base, rs):
    return np.sqrt(v[rs].mean(1)) if base in RMS_KEYS else v[rs].mean(1)


def bootstrap(pc, n_boot=1000, seed=0):
    n = len(next(iter(pc.values()))); rs = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    out = {}
    for k, v in pc.items():
        st = _stat(v, k.split("_")[0], rs); out[k] = [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]
    for c in CONV + ("PM",):
        if f"{c}_l1" in pc:
            st = 0.5 * (_stat(pc[f"{c}_l1"], c, rs) + _stat(pc[f"{c}_l2"], c, rs))
            out[c] = [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]
    return out


def paired(pc_a, pc_b, n_boot=1000, seed=0):
    """a - b with the same resampled cases, per convention."""
    n = len(next(iter(pc_a.values()))); rs = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    out = {}
    keys = [k for k in pc_a if k in pc_b]
    for k in keys:
        b_ = k.split("_")[0]
        d = _stat(pc_a[k], b_, rs) - _stat(pc_b[k], b_, rs)
        full = summarize({k: pc_a[k]})[k] - summarize({k: pc_b[k]})[k]
        out[k] = dict(diff=float(full), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    for c in CONV:
        if f"{c}_l1" in pc_a:
            d = 0.5 * (_stat(pc_a[f"{c}_l1"], c, rs) + _stat(pc_a[f"{c}_l2"], c, rs)) - 0.5 * (_stat(pc_b[f"{c}_l1"], c, rs) + _stat(pc_b[f"{c}_l2"], c, rs))
            full = summarize(pc_a)[c] - summarize(pc_b)[c]
            out[c] = dict(diff=float(full), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
    return out


# ------------------------------------------------------------------------------------------- tests
def selftest(D):
    f = factors(D); rng = np.random.default_rng(0)
    t = rng.random((5, 82)); p = t + 0.01
    s = summarize(pc_spec(D, p, t))
    assert abs(s["C0"] - 0.01) < 1e-12 and abs(s["C1"] - 0.01 * f["f1"]) < 1e-12 and abs(s["C3"] - 0.01 * f["f1"]) < 1e-12
    tm = rng.random((3, 82, 82)).astype(np.float32); pm = tm.copy(); pm[:, OFFD] += 0.02
    s = summarize(pc_map(D, pm, tm))
    assert abs(s["C0"] - 0.02) < 1e-6 and abs(s["C1"] - 0.02 * math.sqrt(82 * 81 / 82 ** 2)) < 1e-6
    s = summarize(pc_phi(np.array([np.pi - 0.1]), np.array([-np.pi + 0.1])))
    assert abs(s["C1"] - 0.2 / np.pi) < 1e-9 and abs(s["DEG"] - np.degrees(0.2)) < 1e-9
    s = summarize(pc_lam(np.array([[0.1, 0.5]]), np.array([[0.0, 0.3]])))
    assert abs(s["C1"] - 0.15) < 1e-12 and abs(s["C0_l2"] - 0.2) < 1e-12
    print("v13_common selftest OK; factors", {k: round(v, 4) for k, v in f.items()})


if __name__ == "__main__":
    D = get_data()
    print({k: len(D.idx[k]) for k in ("train", "val_nb", "test", "band", "P3k", "rb_train", "rb_fit", "rb_es")}, D.K)
    selftest(D)
    try:
        labels(D, D.idx["P3k"][:3]); print("LOCK FAILED")
    except RuntimeError as e:
        print("lock OK:", e)
