"""v12 R6: exploit the predictable part, only if justified; score test and band ONCE.

    python src/v12_r6.py --dry      dry run: no locked labels; the last 400 residual-pool cases (in acquisition order,
                                    200-index gap) are held out from the correction heads and play test / band
    python src/v12_r6.py            the real scoring (refuses to run twice: results_v12/final/DONE)
Decisions (from results_v12/residual_budget.json, blocked CV, L1):
  seeds-only correction  if the best G1 R^2 > 0.02 (spectrum; map separately): a head of the best G1 residual model
                         trained on all 15,000 residual-pool cases, added to L1's prediction (test and band)
  campaign correction    if G3 or G4 adds > 0.02 over the previous group: head on that group (cumulative features),
                         applied on test with each test case's actual predecessors (separate track)
L1 test / band predictions: fresh, 512 shots, full 82 x 82 maps, noise banks per group of 8 (seed 777000 + group).
A corrected map is projected to the nearest valid correlation matrix only if needed (eigenvalues clipped at 1e-6,
unit diagonal restored); the share of maps that needed it is reported.
"""
import os, sys, json, time
import numpy as np

DRY = "--dry" in sys.argv
if not DRY:
    os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import v5_common as C
import v9_common as C9
import v12_lib as L
import v12_r0 as R0
from v5_common import DEV

OUT = os.path.join(L.V12, "final_dryrun" if DRY else "final")
TH = 0.02


def decide():
    p = os.path.join(L.V12, "residual_budget.json")
    if DRY and not os.path.exists(p):                      # code test before the budget exists
        return dict(seeds_spec=dict(apply=True, model="knn"), seeds_map=dict(apply=True, model="knn"),
                    campaign_spec=dict(apply=True, group="G4", model="knn+gbt"), campaign_map=dict(apply=False, group="G4", model="knn+gbt"))
    B = json.load(open(p, encoding="utf-8"))["bases"]["L1"]
    dec = {}
    for tgt in ("spec", "map"):
        inc = B[tgt]["schemes"]["blocked"]["increments"]
        g1 = inc.get("G1", {})
        dec[f"seeds_{tgt}"] = dict(apply=g1.get("best_r2", 0) > TH, r2=g1.get("best_r2"), model=g1.get("best_model"))
        env = {g: v["envelope_r2"] for g, v in inc.items()}
        add3 = env.get("G3", 0) - env.get("G2", env.get("G1", 0)); add4 = env.get("G4", 0) - env.get("G3", 0)
        grp = "G4" if add4 > TH else ("G3" if add3 > TH else None)
        dec[f"campaign_{tgt}"] = dict(apply=grp is not None, group=grp, add_G3=add3, add_G4=add4, model=(inc[grp]["best_model"] if grp else None))
        w = B[tgt]["schemes"]["blocked"].get("G4w")                      # agent addition: windows of earlier residuals
        if w and "G4" in env:
            dec[f"campaignw_{tgt}"] = dict(apply=(w["best_r2"] - env["G4"]) > TH, add_over_G4=w["best_r2"] - env["G4"], model=w["best_model"], group="G4w")
    return dec


def fit_all(model, D, XR, Xe, FkR=None, Fke=None, threads=12, train_mask=None):
    """Train a residual head on the residual pool (optionally a subset) and predict the eval rows."""
    n = len(XR); ne = len(Xe)
    keep = np.arange(n) if train_mask is None else np.nonzero(train_mask)[0]
    Rk = D.R[keep]
    X = np.concatenate([XR[keep], Xe]); Ys = np.concatenate([D.Ys[keep], np.zeros((ne, 82))]); Ym = np.concatenate([D.Ym[keep], np.zeros((ne, D.Ym.shape[1]))])
    m = len(keep); tr = np.arange(m); te = np.arange(m, m + ne)
    nv = m // 10; c0 = m // 2 - nv // 2; va = np.arange(c0, c0 + nv)
    itr = tr[(Rk < Rk[va[0]] - L.GAP) | (Rk > Rk[va[-1]] + L.GAP)]
    fl = [(tr, te, va, itr)]
    Rall = np.concatenate([Rk, np.full(ne, 10 ** 9)])                     # eval rows never fall inside the inner splits of tr
    Fk = None if FkR is None else np.concatenate([FkR[keep], Fke])
    ps, pm, info = L.fit_model(D, X, model, fl, "blocked", Rall, Ys, Ym, Fk, threads)
    if model.startswith("knn"):                    # full-map k-NN stage (v12_mapfix): the map residual is not 20-dimensional
        from scipy.spatial import cKDTree
        k = info["k"][0] if model == "knn" else info["k_stage1"][0]
        _, nb = cKDTree(FkR[keep]).query(Fke, k); nb = nb.reshape(ne, -1)
        s1 = D.Rm[keep][nb].astype(np.float64).mean(1)
        corr_m = s1 if model == "knn" else s1 + (pm[te] - s1 @ D.Bm) @ D.Bm.T
    else:
        corr_m = L.recon(pm[te], D.Bm, D.Rm[keep].astype(np.float64).mean(0))
    return ps[te], corr_m, info


def knn_pair(D, cases, model):
    """Seed-space k-NN features of the residual pool and of the eval cases (G1 metric), for k-NN-based heads."""
    if not model.startswith("knn"):
        return None, None
    Dt = type("X", (), {})(); Dt.R = np.asarray(cases)
    return L.knn_feats(D, "G1"), L.knn_feats(Dt, "G1")


@torch.no_grad()
def base_full(model, cases, seeds):
    perm = np.random.default_rng(1217).permutation(len(cases))
    sd = torch.tensor(seeds[perm], dtype=torch.float32, device=DEV); ix = torch.tensor(cases[perm], dtype=torch.float32, device=DEV)
    S_, M_ = [], []
    for g in range(0, len(cases), 8):
        bank = model.draw_bank(512, torch.Generator().manual_seed(777000 + g // 8))
        o = model(sd[g:g + 8], ix[g:g + 8], bank, use_ckpt=False)
        S_.append(o["spec"].float().cpu().numpy()); M_.append(o["map"].float().cpu().numpy())
    inv = np.argsort(perm)
    return np.concatenate(S_)[inv].astype(np.float64), np.concatenate(M_)[inv].astype(np.float64)


def apply_map(pm, corr):
    I, J = L.iu()
    M = pm.copy()
    M[:, I, J] += corr; M[:, J, I] += corr
    R = 2 * M - 1
    ev = np.linalg.eigvalsh(R)[:, 0]
    bad = ev < -1e-6
    for k in np.nonzero(bad)[0]:
        w, V = np.linalg.eigh(R[k]); w = np.clip(w, 1e-6, None); Rk = (V * w) @ V.T
        d = np.sqrt(np.diag(Rk)); R[k] = Rk / np.outer(d, d)
    return (R + 1) / 2, float(bad.mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(os.path.join(OUT, "DONE")):
        print("final scoring already done; refusing to score test/band twice"); return
    if not DRY:                                   # guard: a dry run must have passed with the current budget file
        dd = os.path.join(L.V12, "final_dryrun", "DONE"); bj = os.path.join(L.V12, "residual_budget.json")
        if not (os.path.exists(dd) and os.path.getmtime(dd) > os.path.getmtime(bj)):
            raise SystemExit("no dry run newer than residual_budget.json; refusing the real scoring")
    t00 = time.time()
    dec = decide()
    print("decisions:", json.dumps(dec), flush=True)
    D5 = C.V5Data(); mean = D5.train_mean("train")
    D = L.Data("L1")
    import data as DM
    allseeds = DM.load_cache()["seeds"]
    FR = D.features()                       # training features exactly as in R2 (locked predecessors missing)
    if DRY:
        hold = np.arange(len(D.R) - 400, len(D.R)); lo = D.R[hold[0]]
        train_mask = D.R < lo - L.GAP
        parts = dict(test=D.R[hold[:200]], band=D.R[hold[200:]])
        tgt = {}
        for p, cs in parts.items():
            pos = [D5._pos[int(n)] for n in cs]
            tgt[p] = dict(spec=D5.ds.raw["spec"][cs] / D5.ds.spec_norm, map=(np.asarray(D5.pool["r"][pos], dtype=np.float64) + 1) / 2)
        is_band_test = np.zeros(200, bool)
    else:
        train_mask = None
        parts = dict(test=D5.idx["test"], band=D5.idx["band"])
        tgt = {p: {k: v for k, v in D5.arrays(p).items() if k in ("spec", "map")} for p in parts}
        is_band_test = D5.is_band[D5.idx["test"]]
        D.unlock()
    model = R0.load_phys("L1", D5)
    base = {p: base_full(model, cs, allseeds[cs]) for p, cs in parts.items()}
    del model; torch.cuda.empty_cache()
    preds = {p: {"L1": base[p]} for p in parts}
    info = {}
    if dec["seeds_spec"]["apply"] or dec["seeds_map"]["apply"]:
        m = dec["seeds_spec"]["model"] if dec["seeds_spec"]["apply"] else dec["seeds_map"]["model"]
        for p, cs in parts.items():
            Fe = D.features(upto="G3", cases=cs)["G1"][0]
            FkR, Fke = knn_pair(D, cs, m)
            cs_, cm_, inf = fit_all(m, D, FR["G1"][0], Fe, FkR, Fke, train_mask=train_mask)
            ps, pm = base[p]
            ps2 = ps + cs_ if dec["seeds_spec"]["apply"] else ps
            pm2, bad = apply_map(pm, cm_) if dec["seeds_map"]["apply"] else (pm, 0.0)
            preds[p]["L1+seeds_head"] = (ps2, pm2); info[f"seeds_head_{p}"] = dict(model=m, projected_maps=bad, fit=inf)
    for key in ("campaign", "campaignw"):
        ds_, dm_ = dec.get(f"{key}_spec", {}), dec.get(f"{key}_map", {})
        if not (ds_.get("apply") or dm_.get("apply")):
            continue
        g = ds_["group"] if ds_.get("apply") else dm_["group"]
        m = ds_["model"] if ds_.get("apply") else dm_["model"]
        cs = parts["test"]
        Fe = D.features(cases=cs)[g][0]
        FkR, Fke = knn_pair(D, cs, m)
        cs_, cm_, inf = fit_all(m, D, FR[g][0], Fe, FkR, Fke, train_mask=train_mask)
        ps, pm = base["test"]
        # the campaign head predicts the whole residual from cumulative features (seeds included), so it also carries the
        # seeds-only part: each target is corrected if its G3/G4 increment OR its seeds-only R^2 passed the threshold
        do_s = ds_.get("apply") or dec["seeds_spec"]["apply"]; do_m = dm_.get("apply") or dec["seeds_map"]["apply"]
        ps2 = ps + cs_ if do_s else ps
        pm2, bad = apply_map(pm, cm_) if do_m else (pm, 0.0)
        preds["test"][f"L1+campaign_{g}"] = (ps2, pm2); info[f"campaign_{g}"] = dict(group=g, model=m, projected_maps=bad, fit=inf, corrected_spec=bool(do_s), corrected_map=bool(do_m))
    res, pcs = {}, {}
    for p in parts:
        for name, (ps, pm) in preds[p].items():
            pc = C9.per_case_all(ps, pm, tgt[p], mean); pcs[(name, p)] = pc
            m_ = C9.summarize_all(pc); m_["ci95"] = C.bootstrap(pc)
            if p == "test":
                m_["test_nonband"] = C9.summarize_all(pc, ~is_band_test)
            res.setdefault(name, {})[p] = m_
            np.savez_compressed(os.path.join(OUT, f"percase_{name}_{p}.npz"), **pc)
            print(f"{name:22s} {p:5s} spec {m_['spec_rmse']:.4f} [{m_['ci95']['spec_rmse'][0]:.4f}, {m_['ci95']['spec_rmse'][1]:.4f}] aligned {m_['al_spec_rmse']:.4f} | "
                  f"map {m_['map_rmse']:.4f} skill {m_['map_skill']:+.3f} valid {m_['map_valid_frac']:.2f}", flush=True)
    paired = {}
    for (name, p), pc in pcs.items():
        if name == "L1":
            continue
        b = pcs[("L1", p)]
        paired[f"{name}_minus_L1_{p}"] = dict(spec=C.paired_boot(pc, b, "spec_mse"), map=C.paired_boot(pc, b, "map_mse"), al_spec=C.paired_boot(pc, b, "al_spec_mse"))
        if p == "test" and not DRY:
            nb = ~is_band_test
            sub = lambda q: {k: v[nb] for k, v in q.items()}
            paired[f"{name}_minus_L1_test_nonband"] = dict(spec=C.paired_boot(sub(pc), sub(b), "spec_mse"), map=C.paired_boot(sub(pc), sub(b), "map_mse"))
    for k, v in paired.items():
        print(f"{k}: spectrum {v['spec']['diff']:+.4f} [{v['spec']['lo']:+.4f}, {v['spec']['hi']:+.4f}] | map {v['map']['diff']:+.4f} [{v['map']['lo']:+.4f}, {v['map']['hi']:+.4f}]", flush=True)
    meta = dict(dry=DRY, started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t00)), finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=(time.time() - t00) / 60,
                n=dict((p, int(len(cs))) for p, cs in parts.items()))
    C.jdump(dict(meta=meta, decisions=dec, models=res, paired=paired, info=info), os.path.join(OUT, "results_final.json"))
    open(os.path.join(OUT, "DONE"), "w", encoding="utf-8").write(meta["finished"])
    print(f"R6 done in {meta['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
