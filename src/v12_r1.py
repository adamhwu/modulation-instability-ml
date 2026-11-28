"""v12 R1: validate the residual-prediction method on L1's SPECTRUM residuals before using it.

    python src/v12_r1.py --models mlp,knn          (GPU queue job)
    python src/v12_r1.py --models gbt --threads 12 (CPU process, runs alongside)
Datasets (all built on the 50,009 U cases so that predecessor features stay consistent):
  orig        L1's real residuals (reference for the recovery numbers)
  neg         Gaussian noise with the per-pixel covariance (82 x 82) of L1's residuals on the pool, i.i.d. over cases
  pa{5,10,20} real + a smooth function of the seeds          (3 random Fourier features of the canonical seeds, each
                                                              times its own smooth spectral shape)
  pb{5,10,20} real + a smooth function of the case index     (3 sums of sinusoids, periods 3,000-30,000 cases)
  pc{5,10,20} real + a function of the seed jump into the case from its predecessor (tanh of the jump size)
  injected variance = 5 / 10 / 20 % of the real residual variance (pool, summed over pixels)
  perm{0..19} real residuals of the pool shuffled across cases (features unchanged)
Recovery = (explained variance with injection - explained variance of orig) / injected variance, same model, group,
scheme.  One JSON per unit in results_v12/r2/r1_*.json (resumable).
"""
import os, sys, json, math, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L
import data as DM

SHARES = (5, 10, 20)


def shapes(sd_pix, n, seed):
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(seed)
    v = gaussian_filter1d(rng.standard_normal((n, 82)), 4.0, axis=1) * sd_pix[None]
    return v / np.sqrt((v ** 2).sum(1, keepdims=True))


def inj_funcs(U):
    """Unit-variance functions on the U cases for the three positive controls (3, 3, 1 functions)."""
    seeds = DM.load_cache()["seeds"]
    rng = np.random.default_rng(77)
    z = L.seed_feats(seeds[U])[:, [0, 1, 3, 4, 5, 6]]
    fa = []
    for j in range(3):
        f = sum(math.cos(0.0) * np.cos(z @ rng.normal(0, 0.8, 6) + rng.uniform(0, 2 * np.pi)) for _ in range(4))
        fa.append((f - f.mean()) / f.std())
    fb = []
    for j in range(3):
        f = sum(np.sin(2 * np.pi * U / rng.uniform(3000, 30000) + rng.uniform(0, 2 * np.pi)) for _ in range(3))
        fb.append((f - f.mean()) / f.std())
    J = np.full(len(U), np.nan); ok = U >= 1
    J[ok] = L.jump(seeds[U[ok]], seeds[U[ok] - 1])[:, 2]
    fc = np.tanh((J - np.nanmedian(J)) / 0.8); fc = (fc - np.nanmean(fc)) / np.nanstd(fc); fc = np.nan_to_num(fc)
    return fa, fb, [fc]


def build_inject(kind, share, D0, fa, fb, fc):
    Y = D0.Ys; tot = ((Y - Y.mean(0)) ** 2).sum(1).mean()
    sd_pix = Y.std(0)
    fs = dict(pa=fa, pb=fb, pc=fc)[kind]
    V = shapes(sd_pix, len(fs), dict(pa=11, pb=12, pc=13)[kind])
    c = sum(f[:, None] * V[j][None] for j, f in enumerate(fs))
    cR = c[D0.jR]; v = ((cR - cR.mean(0)) ** 2).sum(1).mean()
    return c * math.sqrt(share / 100.0 * tot / v)


def units():
    """(dataset, model, group, scheme) in priority order."""
    out = []
    for ds in ("orig", "neg"):
        for g in ("G1", "G2", "G3", "G4"):
            for sc in ("blocked", "random"):
                out.append((ds, g, sc))
    for s in SHARES:
        out += [(f"pa{s}", "G1", "blocked"), (f"pc{s}", "G2", "blocked"), (f"pc{s}", "G3", "blocked"),
                (f"pb{s}", "G1", "random"), (f"pb{s}", "G2", "random"), (f"pb{s}", "G2", "blocked"), (f"pb{s}", "G4", "blocked")]
    for p in range(20):
        for g in ("G1", "G2", "G3", "G4"):
            out.append((f"perm{p}", g, "blocked"))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="mlp,knn"); ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--max-perm-mlp", type=int, default=5); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", default="controls", choices=["controls", "perm"])
    a = ap.parse_args()
    models = a.models.split(",")
    if a.smoke:
        L.MLP_KW.update(dev="cpu", H=64, max_ep=2)
    D0 = L.Data("L1", need_map=False)
    fa, fb, fc = inj_funcs(D0.U)
    cache = {}

    def get(ds):
        if ds in cache:
            return cache[ds]
        cache.clear()
        if ds in ("orig",) or ds.startswith("perm"):
            D = L.Data("L1", need_map=False)
            if ds.startswith("perm"):
                D.Ys = D.Ys[np.random.default_rng(500 + int(ds[4:])).permutation(len(D.Ys))]
        elif ds == "neg":
            Y = D0.Ys; Cv = np.cov(Y.T); Lc = np.linalg.cholesky(Cv + 1e-12 * np.eye(82))
            noise = np.random.default_rng(99).standard_normal((len(D0.U), 82)) @ Lc.T + Y.mean(0)
            D = L.Data("L1", replace_spec=noise, need_map=False)
        else:
            kind, s = ds[:2], int(ds[2:])
            D = L.Data("L1", inject=build_inject(kind, s, D0, fa, fb, fc), need_map=False)
        need_g4 = any(u[0] == ds and u[1] == "G4" for u in units())
        F = D.features(upto="G5" if need_g4 else "G3")
        cache[ds] = (D, F)
        return cache[ds]

    for ds, g, sc in units():
        if ds.startswith("perm") != (a.stage == "perm"):
            continue
        for m in models:
            if m == "knn" and g not in ("G1", "G2"):
                continue
            if m.startswith("knn+") and sc == "random" and ds in ("orig", "neg"):
                continue
            if m == "mlp" and ds.startswith("perm") and int(ds[4:]) >= a.max_perm_mlp:
                continue
            name = f"r1_{ds}_{m}_{g}_{sc}.json"
            if L.done(name):
                continue
            D, F = get(ds)
            X = F[g][0]
            t0 = time.time()
            res = L.run_unit(D, X, m, sc, tag="", Fknn=L.knn_feats(D, g) if m == "knn" else (L.knn_feats(D, "G1") if m.startswith("knn+") else None), threads=a.threads)
            res.update(dataset=ds, group=g)
            if ds[:2] in ("pa", "pb", "pc"):
                inj = D.Ys - D0.Ys
                res["inj_var"] = float(((inj - inj.mean(0)) ** 2).sum(1).mean())
            res["sst_total"] = float(((D.Ys - D.Ys.mean(0)) ** 2).sum(1).mean())
            L.save_json(res, name)
            print(f"{time.strftime('%H:%M:%S')} {name}: spectrum R2 {res['spec']['r2']:+.4f} (folds {res['spec']['r2_fold_min']:+.3f}..{res['spec']['r2_fold_max']:+.3f}) | {time.time() - t0:.0f} s", flush=True)
            if a.smoke:
                return


if __name__ == "__main__":
    main()
