"""v12 shared code: residuals of the frozen base models on the residual pool, feature groups, cross-validation
schemes, residual models (k-NN in seed space, LightGBM, wide MLP) and held-out R^2.

Residual r = measured - predicted.  Spectrum: 82 values.  Map: upper triangle of the off-diagonal mask (|i - j| > 4,
3,321 values, (r + 1) / 2 units); residual models predict its scores on the top 20 principal components of L1's map
residuals (basis fitted once on the residual pool), and the full map residual is reconstructed as
mu_fold + B (q - B^T mu_fold).  GBT predicts the spectrum through the top 10 components of the base model's own
spectrum residuals (reconstructed the same way); MLP and k-NN predict the 82 values directly.
Held-out R^2 = 1 - SSE / SST pooled over held-out cases and all components, SST about the TRAINING-fold mean (so the
constant part is not counted as predictable; it is reported separately as the bias share 1 - SST / sum r^2).
Feature groups (cumulative; seeds in canonical order lambda_1 <= lambda_2, which makes every model exactly symmetric
under seed exchange):
  G1 seeds (11)   G2 + case index (1)
  G3 + previous 5 cases' seeds (6 each), seed jumps between consecutive cases (3 each: d lambda_1, d lambda_2, pairing-
     free jump size), phase of the ~316-case environmental cycle (cos, sin)
  G4 + previous 5 cases' measured residuals: spectrum residual on the base model's top 8 components, oracle trace
     offset and gain of the measured spectrum vs the base prediction, map residual on L1's top 5 map components,
     missing flag (predecessor is a locked test / band-set case or n - k < 0)
  G5 + the case's own log total measured power and oracle offset / gain (diagnostic: uses its own measurement)
Folds: random 5-fold (rng 1215), and blocked 5-fold = 5 contiguous blocks of the residual pool in acquisition order,
training cases within 200 case indices of the held-out block removed.  Inner validation (early stopping, k):
random 10% of the training fold (random scheme) / a contiguous 10% chunk with a 200-index gap (blocked scheme).
"""
import os, sys, json, math, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v5_common import ROOT

V12 = os.path.join(ROOT, "results_v12"); CA = os.path.join(V12, "cache"); OUT = os.path.join(V12, "r2")
os.makedirs(OUT, exist_ok=True)
NPRED, PERIOD, GAP = 5, 316.5, 200
K_SPEC_GBT, K_MAP, K_PREV_SPEC, K_PREV_MAP = 10, 20, 8, 5
GROUPS = ("G1", "G2", "G3", "G4", "G5")
BANDS = [np.asarray(b) for b in np.array_split(np.arange(82), 8)]
_IU = None


def iu():
    global _IU
    if _IU is None:
        from v4_common import offdiag_mask
        _IU = np.nonzero(np.triu(offdiag_mask(), 1))
    return _IU


def canon(sd):
    sd = np.asarray(sd, dtype=np.float64); out = sd.copy(); sw = sd[:, 0] > sd[:, 1]
    out[sw, 0], out[sw, 1], out[sw, 2], out[sw, 3] = sd[sw, 1], sd[sw, 0], sd[sw, 3], sd[sw, 2]
    return out


def seed_feats(sd):
    c = canon(sd); l1, l2, p1, p2 = c.T
    return np.stack([(l1 - 1553.4) / 1.2, (l2 - 1553.4) / 1.2, (l2 - l1) / 1.2, np.cos(p1), np.sin(p1), np.cos(p2), np.sin(p2),
                     np.cos(p1 - p2), np.sin(p1 - p2), np.cos(p1 + p2), np.sin(p1 + p2)], 1)


def jump(sa, sb):
    a, b = canon(sa), canon(sb)
    J = np.minimum(np.maximum(abs(a[:, 0] - b[:, 0]), abs(a[:, 1] - b[:, 1])), np.maximum(abs(a[:, 0] - b[:, 1]), abs(a[:, 1] - b[:, 0])))
    return np.stack([a[:, 0] - b[:, 0], a[:, 1] - b[:, 1], J], 1)


def oracle_dg(pred, meas, chunk=2000):
    """Best trace offset d (|d| <= 1.5 px) and gain g with meas ~ g * shift(pred, d), per case."""
    import v9_common as C9
    d = np.full(len(pred), np.nan); g = np.full(len(pred), np.nan)
    for a in range(0, len(pred), chunk):
        p, y = pred[a:a + chunk].astype(np.float64), meas[a:a + chunk].astype(np.float64)
        ok = np.isfinite(y).all(1)
        cand = np.einsum("dij,nj->ndi", C9.WM, p)
        gk = (cand * y[:, None]).sum(-1) / (cand * cand).sum(-1)
        e = ((gk[:, :, None] * cand - y[:, None]) ** 2).sum(-1); k = np.nan_to_num(e, nan=np.inf).argmin(1)
        dd, gg = C9.SHIFTS[k], gk[np.arange(len(p)), k]
        dd[~ok] = np.nan; gg[~ok] = np.nan
        d[a:a + chunk], g[a:a + chunk] = dd, gg
    return d, g


# ------------------------------------------------------------------------------------------- data
class Data:
    """Everything for one base model on the residual pool.  inject: optional dict(spec=(nU, 82) array added to the
    spectrum residual of every U case) for the controls; replace_spec: (nU, 82) array replacing it."""

    def __init__(self, base, inject=None, replace_spec=None, map_basis="L1", need_map=True):
        S = dict(np.load(os.path.join(CA, "sets.npz")))
        self.base, self.S = base, S
        U, R = S["U"], S["R"]
        self.U, self.R = U, R
        self.jR = np.searchsorted(U, R); assert np.array_equal(U[self.jR], R)
        T = np.load(os.path.join(CA, "targets.npz"))
        P = np.load(os.path.join(CA, f"pred_{base}.npz"))
        assert np.array_equal(T["U"], U) and np.array_equal(P["U"], U)
        self.seeds_U = T["seeds"]
        self.meas_spec_U = T["spec"].astype(np.float64)
        self.pred_spec_U = P["spec"].astype(np.float64)
        rs = self.meas_spec_U - self.pred_spec_U
        if replace_spec is not None:
            rs = np.where(np.isfinite(rs), replace_spec, np.nan)
        if inject is not None:
            rs = rs + inject
        self.rs_U = rs
        self.Ys = rs[self.jR]
        self.mc = None
        if "mc_idx" in P.files:
            j = np.searchsorted(U, P["mc_idx"])
            self.mc = dict(idx=P["mc_idx"], spec_a=self.pred_spec_U[j], spec_b=P["mc_spec"].astype(np.float64),
                           map_a=P["mapu"][j].astype(np.float32), map_b=P["mc_mapu"].astype(np.float32))
        # spectrum basis of this base model's residuals (pool)
        Yc = self.Ys - self.Ys.mean(0)
        _, sv, Vt = np.linalg.svd(Yc, full_matrices=False)
        self.Bs = Vt[:max(K_SPEC_GBT, K_PREV_SPEC)].T
        self.spec_cover = float((sv[:K_SPEC_GBT] ** 2).sum() / (sv ** 2).sum())
        self.need_map = need_map
        if need_map:
            tm, pm = T["mapu"], P["mapu"]
            self.Rm = (tm[self.jR].astype(np.float32) - pm[self.jR].astype(np.float32))       # (15000, 3321)
            bp = os.path.join(CA, f"map_basis_{map_basis}.npz")
            if not os.path.exists(bp):
                assert base == map_basis, "fit the map basis on the L1 residuals first"
                Mc = self.Rm - self.Rm.mean(0)
                Cv = (Mc.T.astype(np.float64) @ Mc.astype(np.float64)) / len(Mc)
                ev, V = np.linalg.eigh(Cv); ev, V = ev[::-1], V[:, ::-1]
                tmp = bp[:-4] + f".tmp{os.getpid()}.npz"
                np.savez(tmp, B=V[:, :K_MAP].astype(np.float32), ev=ev[:200], total=np.array(ev.sum())); os.replace(tmp, bp)
            zb = np.load(bp); self.Bm = zb["B"].astype(np.float64)
            self.map_cover_basis_fit = float(zb["ev"][:K_MAP].sum() / zb["total"])
            Mc = self.Rm - self.Rm.mean(0)
            tot = float((Mc.astype(np.float64) ** 2).sum())
            self.map_cover = float(((Mc.astype(np.float64) @ self.Bm) ** 2).sum() / tot)
            self.Ym = self.Rm.astype(np.float64) @ self.Bm                                    # uncentred scores (15000, 20)
            # map residual scores of every U case (predecessor features), chunked
            self.rmsc_U = np.full((len(U), K_PREV_MAP), np.nan)
            B5 = self.Bm[:, :K_PREV_MAP].astype(np.float32)
            for a in range(0, len(U), 4000):
                d_ = tm[a:a + 4000].astype(np.float32) - pm[a:a + 4000].astype(np.float32)
                self.rmsc_U[a:a + 4000] = d_ @ B5
            del tm, pm
        self.locked_U = S["locked"]
        self._dg = None

    def unlock(self):
        """FINAL scoring only (MI_TEST_UNLOCK=1): residuals of the locked U cases (test / band-set predecessors) from
        their measured spectra and maps, so the campaign model sees each test case's actual predecessors."""
        assert os.environ.get("MI_TEST_UNLOCK") == "1"
        import v5_common as C
        D5 = C.V5Data()
        T = np.load(os.path.join(CA, "targets.npz")); P = np.load(os.path.join(CA, f"pred_{self.base}.npz"))
        I, J = iu()
        lk = np.nonzero(self.locked_U)[0]
        sel = D5._sel; pos = D5._pos
        pm = P["mapu"]
        for j in lk:
            n = int(self.U[j])
            y = D5.ds.raw["spec"][n] / D5.ds.spec_norm
            self.rs_U[j] = y - self.pred_spec_U[j]
            self.meas_spec_U[j] = y
            r = D5.ds.raw["maps"][sel[n]] if n in sel else np.asarray(D5.pool["r"][pos[n]], dtype=np.float64)
            if self.need_map:
                self.rmsc_U[j] = ((((r[I, J] + 1) / 2) - pm[j].astype(np.float64)) @ self.Bm[:, :K_PREV_MAP])
        self.locked_U = np.zeros_like(self.locked_U)
        self._dg = None

    def window_feats(self, R, spsc, d_, g_, windows=((6, 20), (21, 100))):
        """Mean of the earlier cases' residual summaries (spectrum top-8 scores, offset, gain, map top-5 scores) over
        case-index windows [n - b, n - a]; only unlocked U cases that are not training cases of the base models
        (their residuals are in-sample).  Plus the number of cases averaged."""
        tr = np.load(os.path.join(ROOT, "results_v5", "sets_v5.npz"))["train"]
        ok = ~self.locked_U & np.isfinite(self.rs_U[:, 0]) & ~np.isin(self.U, tr)
        parts = [spsc, d_[:, None], g_[:, None]] + ([self.rmsc_U] if self.need_map else [])
        V = np.concatenate(parts, 1)
        K = V.shape[1]
        A = np.zeros((60001, K)); Cn = np.zeros(60001)
        A[self.U[ok] + 1] = np.nan_to_num(V[ok]); Cn[self.U[ok] + 1] = 1.0
        A = np.cumsum(A, 0); Cn = np.cumsum(Cn)
        cols, names = [], []
        nm0 = [f"spc{i + 1}" for i in range(K_PREV_SPEC)] + ["off", "gain"] + ([f"mpc{i + 1}" for i in range(K_PREV_MAP)] if self.need_map else [])
        for a, b in windows:
            hi = np.clip(R - a, -1, 59999) + 1; lo = np.clip(R - b - 1, -1, 59999) + 1
            n = Cn[hi] - Cn[lo]
            m = (A[hi] - A[lo]) / np.maximum(n, 1)[:, None]; m[n < 1] = np.nan
            cols += [m, n[:, None]]; names += [f"w{a}_{b}_{x}" for x in nm0] + [f"w{a}_{b}_count"]
        return np.concatenate(cols, 1), names

    # oracle offset / gain of the measured spectrum vs the base prediction, every U case
    def dg_U(self):
        if self._dg is None:
            self._dg = oracle_dg(self.pred_spec_U, self.pred_spec_U + self.rs_U)
        return self._dg

    def features(self, upto="G5", cases=None):
        """Dict group -> feature matrix for the residual pool (or for `cases`, which must be in U together with their
        predecessors) and column names.  Cumulative groups."""
        U = self.U
        R = self.R if cases is None else np.asarray(cases)
        import data as DM
        allseeds = DM.load_cache()["seeds"]
        cols, names = [], []
        f1 = seed_feats(allseeds[R]); cols.append(f1); names += ["l1", "l2", "dl", "c1", "s1", "c2", "s2", "cd", "sd", "cs", "ss"]
        out = {"G1": (np.concatenate(cols, 1), list(names))}
        cols.append((R / 60000.0)[:, None]); names.append("index")
        out["G2"] = (np.concatenate(cols, 1), list(names))
        prev = R[:, None] - np.arange(1, NPRED + 1)[None]                                      # (n, 5)
        for k in range(NPRED):
            m = prev[:, k]; ok = m >= 0
            sk = np.full((len(R), 6), np.nan); sk[ok] = seed_feats(allseeds[m[ok]])[:, [0, 1, 3, 4, 5, 6]]
            cols.append(sk); names += [f"p{k + 1}_{n}" for n in ("l1", "l2", "c1", "s1", "c2", "s2")]
            later = R - k
            jk = np.full((len(R), 3), np.nan); ok2 = (m >= 0)
            jk[ok2] = jump(allseeds[later[ok2]], allseeds[m[ok2]])
            cols.append(jk); names += [f"j{k + 1}_{n}" for n in ("dl1", "dl2", "size")]
        ph = 2 * np.pi * R / PERIOD
        cols.append(np.stack([np.cos(ph), np.sin(ph)], 1)); names += ["cyc_c", "cyc_s"]
        out["G3"] = (np.concatenate(cols, 1), list(names))
        if upto == "G3":
            return out
        d_, g_ = self.dg_U()
        pos = {int(n): j for j, n in enumerate(U)}
        spsc = self.rs_U @ self.Bs[:, :K_PREV_SPEC]
        for k in range(NPRED):
            m = prev[:, k]
            j = np.array([pos.get(int(x), -1) for x in m])
            miss = (j < 0) | (m < 0)
            jj = np.where(miss, 0, j)
            miss = miss | self.locked_U[jj] | ~np.isfinite(self.rs_U[jj, 0])
            blk = [spsc[jj], d_[jj][:, None], g_[jj][:, None]]
            nm = [f"r{k + 1}_spc{i + 1}" for i in range(K_PREV_SPEC)] + [f"r{k + 1}_off", f"r{k + 1}_gain"]
            if self.need_map:
                blk.append(self.rmsc_U[jj]); nm += [f"r{k + 1}_mpc{i + 1}" for i in range(K_PREV_MAP)]
            b = np.concatenate(blk, 1); b[miss] = np.nan
            cols.append(b); cols.append(miss[:, None].astype(np.float64)); names += nm + [f"r{k + 1}_missing"]
        out["G4"] = (np.concatenate(cols, 1), list(names))
        # G4w (agent addition): G4 + window means of earlier measured residuals (online information)
        wb, wn = self.window_feats(R, spsc, d_, g_)
        out["G4w"] = (np.concatenate(cols + [wb], 1), list(names) + wn)
        jR = self.jR if cases is None else np.searchsorted(U, R)
        meas = self.pred_spec_U[jR] + self.rs_U[jR]
        cols.append(np.stack([np.log(np.clip(meas.sum(1), 1e-6, None)), d_[jR], g_[jR]], 1)); names += ["own_logpow", "own_off", "own_gain"]
        out["G5"] = (np.concatenate(cols, 1), list(names))
        return out


# ------------------------------------------------------------------------------------------- folds
def folds(R, scheme, n_sub=None, seed=1215):
    """List of (train, held-out, inner-val, inner-train) index arrays into R (sorted by case index)."""
    n = len(R)
    out = []
    if scheme == "random":
        perm = np.random.default_rng(seed).permutation(n); parts = np.array_split(perm, 5)
        for f in range(5):
            te = np.sort(parts[f]); tr = np.sort(np.concatenate([parts[g] for g in range(5) if g != f]))
            p2 = np.random.default_rng(seed + 1 + f).permutation(tr); nv = len(tr) // 10
            out.append((tr, te, np.sort(p2[:nv]), np.sort(p2[nv:])))
    else:
        parts = np.array_split(np.arange(n), 5)
        for f in range(5):
            te = parts[f]; lo, hi = R[te[0]], R[te[-1]]
            tr = np.nonzero((R < lo - GAP) | (R > hi + GAP))[0]
            # inner val: contiguous 10% chunk of the training cases (in order), centred in the largest training segment
            nv = len(tr) // 10
            seg_break = np.nonzero(np.diff(tr) > 1)[0]
            segs = np.split(tr, seg_break + 1); s = max(segs, key=len)
            c0 = max(0, len(s) // 2 - nv // 2); va = s[c0:c0 + nv]
            vlo, vhi = R[va[0]], R[va[-1]]
            itr = tr[(R[tr] < vlo - GAP) | (R[tr] > vhi + GAP)]
            out.append((tr, te, va, itr))
    return out


# ------------------------------------------------------------------------------------------- evaluation
def r2_eval(Y, preds, fl, pix_groups=None):
    """Y (n, d) full residuals, preds (n, d) held-out reconstructions (rows filled per fold), fl = folds.
    Returns dict(r2 pooled, r2 per fold, bias share, per-component r2, sse/sst)."""
    sse = np.zeros(Y.shape[1]); sst = np.zeros(Y.shape[1]); sr = np.zeros(Y.shape[1]); per = []
    for tr, te, _, _ in fl:
        mu = Y[tr].mean(0)
        e = ((Y[te] - preds[te]) ** 2).sum(0); t = ((Y[te] - mu) ** 2).sum(0)
        sse += e; sst += t; sr += (Y[te] ** 2).sum(0); per.append(float(1 - e.sum() / t.sum()))
    r = dict(r2=float(1 - sse.sum() / sst.sum()), r2_folds=per, r2_fold_sd=float(np.std(per)), r2_fold_min=float(min(per)), r2_fold_max=float(max(per)),
             bias_share=float(1 - sst.sum() / sr.sum()), mse=float(sse.sum() / (len(Y) * Y.shape[1])), sst_mse=float(sst.sum() / (len(Y) * Y.shape[1])))
    r["r2_comp"] = (1 - sse / np.maximum(sst, 1e-30)).tolist() if Y.shape[1] <= 82 else None
    if pix_groups is not None:
        r["r2_groups"] = [float(1 - sse[g].sum() / sst[g].sum()) for g in pix_groups]
    return r


def map_blocks():
    I, J = iu()
    bi = np.zeros(82, int)
    for b, g in enumerate(BANDS):
        bi[g] = b
    a, c = bi[I], bi[J]
    return [np.nonzero((np.minimum(a, c) == p) & (np.maximum(a, c) == q))[0] for p in range(8) for q in range(p, 8)]


def recon(q, B, mu):
    """Full residual from predicted (uncentred) scores q: mu + B (q - B^T mu)."""
    return mu[None] + (q - (mu @ B)[None]) @ B.T


# ------------------------------------------------------------------------------------------- residual models
def _std(X, tr):
    m = np.nanmean(X[tr], 0); s = np.nanstd(X[tr], 0); s[~np.isfinite(s) | (s < 1e-9)] = 1.0; m[~np.isfinite(m)] = 0.0
    return np.nan_to_num((X - m) / s, nan=0.0)


def fit_knn(Fx, Ys, Ym, fl, ks=(5, 10, 20, 40, 80, 160, 320, 640)):
    """Uniform k-NN mean of the neighbours' residuals; k chosen on the inner validation split."""
    from scipy.spatial import cKDTree
    ps = np.zeros_like(Ys); pm = None if Ym is None else np.zeros_like(Ym); chosen = []
    ws, wm = 1.0 / Ys.var(0).sum(), (0.0 if Ym is None else 1.0 / Ym.var(0).sum())
    for tr, te, va, itr in fl:
        t = cKDTree(Fx[itr]); _, nb = t.query(Fx[va], max(ks))
        best = None
        for k in ks:
            e = ws * ((Ys[itr][nb[:, :k]].mean(1) - Ys[va]) ** 2).sum()
            if Ym is not None:
                e += wm * ((Ym[itr][nb[:, :k]].mean(1) - Ym[va]) ** 2).sum()
            if best is None or e < best[0]:
                best = (e, k)
        k = best[1]; chosen.append(k)
        t = cKDTree(Fx[tr]); _, nb = t.query(Fx[te], k)
        nb = nb.reshape(len(te), -1)
        ps[te] = Ys[tr][nb].mean(1)
        if Ym is not None:
            pm[te] = Ym[tr][nb].mean(1)
    return ps, pm, dict(k=chosen)


def knn_stage1(Fx, Ys, Ym, fl, scheme, R):
    """Stacking stage 1 (agent addition): per outer fold, the k-NN seed-space estimate for the held-out rows and an
    out-of-fold estimate for the training rows (inner 5-fold of the same scheme, same k).  Returns per-fold lists."""
    from scipy.spatial import cKDTree
    _, _, info = fit_knn(Fx, Ys, Ym, fl)
    out = []
    for (tr, te, va, itr), k in zip(fl, info["k"]):
        s_tr = np.zeros((len(tr), Ys.shape[1])); m_tr = None if Ym is None else np.zeros((len(tr), Ym.shape[1]))
        for itr2, ite2, _, _ in folds(R[tr], scheme, seed=4321):
            t = cKDTree(Fx[tr[itr2]]); _, nb = t.query(Fx[tr[ite2]], k); nb = nb.reshape(len(ite2), -1)
            s_tr[ite2] = Ys[tr[itr2]][nb].mean(1)
            if Ym is not None:
                m_tr[ite2] = Ym[tr[itr2]][nb].mean(1)
        t = cKDTree(Fx[tr]); _, nb = t.query(Fx[te], k); nb = nb.reshape(len(te), -1)
        s_te = Ys[tr][nb].mean(1); m_te = None if Ym is None else Ym[tr][nb].mean(1)
        S = np.zeros_like(Ys); S[tr], S[te] = s_tr, s_te
        M_ = None
        if Ym is not None:
            M_ = np.zeros_like(Ym); M_[tr], M_[te] = m_tr, m_te
        out.append((S, M_))
    return out, info["k"]


def gbt_params(threads):
    return dict(objective="l2", learning_rate=0.05, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                lambda_l2=1.0, num_threads=threads, verbose=-1, seed=7, deterministic=True, force_col_wise=True)


def fit_gbt(X, T, fl, threads=12, max_rounds=2000, importance=None):
    """One LightGBM model per target column of T (n, K).  Returns held-out predictions (n, K), rounds used, and
    optionally the permutation importance: dict name -> column indices; R^2 drop in the T space per fold."""
    import lightgbm as lgb
    Tl = T if isinstance(T, list) else [T] * len(fl)                                           # per-fold targets (stacking)
    P = np.zeros_like(Tl[0]); rounds = []
    imp = {nm: np.zeros(Tl[0].shape[1]) for nm in (importance or {})}
    base_sse = np.zeros(Tl[0].shape[1])
    rng = np.random.default_rng(3)
    for (tr, te, va, itr), T in zip(fl, Tl):
        models = []
        for c in range(T.shape[1]):
            dtr = lgb.Dataset(X[itr], T[itr, c], free_raw_data=False); dva = lgb.Dataset(X[va], T[va, c], reference=dtr)
            b = lgb.train(gbt_params(threads), dtr, max_rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
            models.append(b); rounds.append(b.best_iteration)
            P[te, c] = b.predict(X[te], num_iteration=b.best_iteration)
        if importance:
            base_sse += ((P[te] - T[te]) ** 2).sum(0)
            for nm, cidx in importance.items():
                Xp = X[te].copy(); pr = rng.permutation(len(te)); Xp[:, cidx] = Xp[pr][:, cidx]
                pp = np.stack([m.predict(Xp, num_iteration=m.best_iteration) for m in models], 1)
                imp[nm] += ((pp - T[te]) ** 2).sum(0)
    info = dict(rounds_median=float(np.median(rounds)), rounds_max=int(max(rounds)))
    if importance:
        info["perm_sse"] = {nm: v.tolist() for nm, v in imp.items()}; info["base_sse"] = base_sse.tolist()
    return P, info


def fit_mlp(X, Ys, Ym, fl, H=1024, drop=0.2, max_ep=150, patience=12, B=256, lr=1e-3, wd=1e-4, seed=0, dev="cuda"):
    """Wide 2-hidden-layer MLP (d -> H -> H -> 82 + 20, GELU, dropout), the 5 fold models trained at once (batched
    weights).  Loss = sum sq. error / training-fold total variance, spectrum and map parts (each ~ 1 - R^2).
    Early stopping on the inner validation split, best epoch kept per fold."""
    import torch
    torch.manual_seed(seed)
    F_ = len(fl); n, d = X.shape
    Xs = [torch.tensor(_std(X, tr), dtype=torch.float32, device=dev) for tr, _, _, _ in fl]
    Ysl = Ys if isinstance(Ys, list) else [Ys] * F_                                            # per-fold targets (stacking)
    Yml = Ym if isinstance(Ym, list) else [Ym] * F_
    Ylist = [np.concatenate([a] + ([b] if b is not None else []), 1) for a, b in zip(Ysl, Yml)]
    Y = Ylist[0]; ds = Ysl[0].shape[1]; Ym = Yml[0]
    Yf = torch.stack([torch.tensor(y, dtype=torch.float32, device=dev) for y in Ylist])         # (F, n, O)
    mus, ws = [], []
    for (tr, _, _, itr), Yk, Ysk, Ymk in zip(fl, Ylist, Ysl, Yml):
        mu = Yk[itr].mean(0); mus.append(mu)
        w = np.zeros(Yk.shape[1]); w[:ds] = 1.0 / ((Ysk[itr] - mu[:ds]) ** 2).sum(1).mean()
        if Ymk is not None:
            w[ds:] = 1.0 / ((Ymk[itr] - mu[ds:]) ** 2).sum(1).mean()
        ws.append(w)
    MU = torch.tensor(np.stack(mus), dtype=torch.float32, device=dev)[:, None]; W = torch.tensor(np.stack(ws), dtype=torch.float32, device=dev)[:, None]
    O = Y.shape[1]
    sc = torch.sqrt(1.0 / W)                                                                    # output scale per fold / component
    def init(i, o):
        return torch.nn.Parameter((torch.randn(F_, i, o, device=dev) * math.sqrt(2.0 / i)))
    W1, W2, W3 = init(d, H), init(H, H), torch.nn.Parameter(torch.zeros(F_, H, O, device=dev))
    b1, b2, b3 = [torch.nn.Parameter(torch.zeros(F_, 1, k, device=dev)) for k in (H, H, O)]
    params = [W1, W2, W3, b1, b2, b3]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    act = torch.nn.functional.gelu

    def fwd(xb, train):
        h = act(torch.bmm(xb, W1) + b1)
        if train:
            h = torch.nn.functional.dropout(h, drop, True)
        h = act(torch.bmm(h, W2) + b2)
        if train:
            h = torch.nn.functional.dropout(h, drop, True)
        return MU + (torch.bmm(h, W3) + b3) * sc / math.sqrt(O)

    itrs = [torch.tensor(itr, device=dev) for _, _, _, itr in fl]
    vas = [torch.tensor(va, device=dev) for _, _, va, _ in fl]
    nv = max(len(v) for v in vas)
    vpad = torch.stack([torch.cat([v, v[:nv - len(v)]]) if len(v) < nv else v for v in vas])
    vmask = torch.stack([(torch.arange(nv, device=dev) < len(v)).float() for v in vas])
    XV = torch.stack([Xs[f][vpad[f]] for f in range(F_)]); YV = torch.stack([Yf[f][vpad[f]] for f in range(F_)])
    steps = max(len(i) for i in itrs) // B
    g = torch.Generator(device=dev).manual_seed(seed + 1)
    best = [float("inf")] * F_; best_ep = [0] * F_; best_state = [None] * F_
    for ep in range(max_ep):
        for _ in range(steps):
            idx = torch.stack([itrs[f][torch.randint(0, len(itrs[f]), (B,), device=dev, generator=g)] for f in range(F_)])
            xb = torch.stack([Xs[f][idx[f]] for f in range(F_)]); yb = torch.stack([Yf[f][idx[f]] for f in range(F_)])
            loss = (((fwd(xb, True) - yb) ** 2) * W).sum(-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            e = ((((fwd(XV, False) - YV) ** 2) * W).sum(-1) * vmask).sum(1) / vmask.sum(1)
        for f in range(F_):
            if float(e[f]) < best[f]:
                best[f], best_ep[f] = float(e[f]), ep
                best_state[f] = [p.detach()[f].clone() for p in params]
        if all(ep - best_ep[f] >= patience for f in range(F_)):
            break
    with torch.no_grad():
        for f in range(F_):
            for p, s in zip(params, best_state[f]):
                p[f] = s
        P = np.zeros_like(Y)
        for f, (tr, te, _, _) in enumerate(fl):
            xb = Xs[f][torch.tensor(te, device=dev)][None].expand(F_, -1, -1).contiguous()
            P[te] = fwd(xb, False)[f].cpu().numpy()
    return P[:, :ds], (P[:, ds:] if Ym is not None else None), dict(best_epoch=best_ep, epochs=ep + 1, n_params=int(d * H + H * H + H * O + 2 * H + O))


# ------------------------------------------------------------------------------------------- one evaluation unit
def run_unit(D, X, model, scheme, fl=None, tag="", Fknn=None, threads=12, importance=None, save_pred=True, sub=None):
    """Fit `model` on features X with `scheme` folds; R^2 for spectrum and map.  Returns dict and saves predictions."""
    R = D.R if sub is None else D.R[sub]
    Ys = D.Ys if sub is None else D.Ys[sub]
    Ym = (D.Ym if sub is None else D.Ym[sub]) if D.need_map else None
    Rm = (D.Rm if sub is None else D.Rm[sub]) if D.need_map else None
    fl = fl or folds(R, scheme)
    t0 = time.time()
    ps, pm, info = fit_model(D, X, model, fl, scheme, R, Ys, Ym, Fknn, threads, importance)
    res = dict(model=model, scheme=scheme, tag=tag, minutes=(time.time() - t0) / 60, info=info, n=int(len(R)))
    res["spec"] = r2_eval(Ys, ps, fl, BANDS)
    if Ym is not None:
        PM = np.zeros(Rm.shape, np.float32)
        for tr, te, _, _ in fl:
            PM[te] = recon(pm[te], D.Bm, Rm[tr].astype(np.float64).mean(0)).astype(np.float32)
        res["map"] = r2_eval(Rm, PM, fl, map_blocks())
        # R^2 inside the 20-component subspace
        sse = sst = 0.0
        for tr, te, _, _ in fl:
            mu = Ym[tr].mean(0); sse += ((Ym[te] - pm[te]) ** 2).sum(); sst += ((Ym[te] - mu) ** 2).sum()
        res["map"]["r2_subspace"] = float(1 - sse / sst)
        del PM
    if save_pred and tag:
        np.savez_compressed(os.path.join(OUT, f"pred_{tag}.npz"), spec=ps.astype(np.float32), **({"mapq": pm.astype(np.float32)} if pm is not None else {}))
    return res


def fit_model(D, X, model, fl, scheme, R, Ys, Ym, Fknn=None, threads=12, importance=None):
    """Held-out predictions (rows te of every fold): spectrum residual (n, 82) and map scores (n, 20) or None."""
    if model in ("knn+gbt", "knn+mlp"):
        st, ks = knn_stage1(Fknn, Ys, Ym, fl, scheme, R)
        Ys2 = [Ys - S for S, _ in st]; Ym2 = [Ym - M_ for _, M_ in st] if Ym is not None else None
        if model == "knn+gbt":
            T2 = [np.concatenate([a @ D.Bs[:, :K_SPEC_GBT]] + ([b] if b is not None else []), 1) for a, b in zip(Ys2, Ym2 or [None] * len(fl))]
            P, info = fit_gbt(X, T2, fl, threads=threads, importance=importance)
            ps = np.zeros_like(Ys); pm = None if Ym is None else np.zeros_like(Ym)
            for f, (tr, te, _, _) in enumerate(fl):
                ps[te] = st[f][0][te] + recon(P[te, :K_SPEC_GBT], D.Bs[:, :K_SPEC_GBT], Ys2[f][tr].mean(0))
                if Ym is not None:
                    pm[te] = st[f][1][te] + P[te, K_SPEC_GBT:]
        else:
            p2s, p2m, info = fit_mlp(X, Ys2, Ym2, fl, **MLP_KW)
            ps = np.zeros_like(Ys); pm = None if Ym is None else np.zeros_like(Ym)
            for f, (tr, te, _, _) in enumerate(fl):
                ps[te] = st[f][0][te] + p2s[te]
                if Ym is not None:
                    pm[te] = st[f][1][te] + p2m[te]
        info["k_stage1"] = ks
    elif model == "knn":
        ps, pm, info = fit_knn(Fknn, Ys, Ym, fl)
    elif model == "gbt":
        Ts = Ys @ D.Bs[:, :K_SPEC_GBT]
        T = np.concatenate([Ts] + ([Ym] if Ym is not None else []), 1)
        imp_cols = None
        P, info = fit_gbt(X, T, fl, threads=threads, importance=importance)
        Pq, pm = P[:, :K_SPEC_GBT], (P[:, K_SPEC_GBT:] if Ym is not None else None)
        ps = np.zeros_like(Ys)
        for tr, te, _, _ in fl:
            ps[te] = recon(Pq[te], D.Bs[:, :K_SPEC_GBT], Ys[tr].mean(0))
    elif model == "mlp":
        ps, pm, info = fit_mlp(X, Ys, Ym, fl, **MLP_KW)
    else:
        raise ValueError(model)
    return ps, pm, info


def knn_feats(D, group):
    """Seed-space metric for k-NN: canonical seeds scaled by the v11 pair-floor sensitivities (per nm, per rad)."""
    import data as DM
    fl = json.load(open(os.path.join(ROOT, "results_v11", "floor.json"), encoding="utf-8"))["floors"]["raw"]["radii"]["0.1nm_0.6rad"]
    sl, sp = math.sqrt(fl["c_lam"]), math.sqrt(fl["c_phi"])
    c = canon(DM.load_cache()["seeds"][D.R])
    F = np.concatenate([c[:, :2] * sl, np.cos(c[:, 2:]) * sp, np.sin(c[:, 2:]) * sp], 1)
    if group == "G2":
        F = np.concatenate([F, (D.R / 60000.0)[:, None] * KNN_INDEX_SCALE * sl], 1)
    return F


KNN_INDEX_SCALE = 30.0      # 1 nm of seed wavelength ~ 2,000 cases of acquisition order
MLP_KW = {}                 # smoke tests: dict(dev="cpu", H=64, max_ep=2)


def save_json(obj, name):
    import v5_common as C
    C.jdump(obj, os.path.join(OUT, name))


def done(name):
    return os.path.exists(os.path.join(OUT, name))
