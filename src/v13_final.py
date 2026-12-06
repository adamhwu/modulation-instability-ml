"""v13 FINAL: score every model on the six paper tasks ONCE on test (200), the band set (1,000) and P3k (3,000).

    python src/v13_final.py              # refuses to run twice (results_v13/final/DONE)
    MI_FINAL_DRYRUN=1 MI_DRY_DIR=<dir> python src/v13_final.py      # code-path check without held-out labels
The only v13 code that reads test / band / P3k labels (inputs of tasks 3-6 are the measured spectra / maps).
Models per task:
  T1 seeds -> spectrum, T2 seeds -> map:  BR (v9 16-head bridge, mean of heads), BRk (OPTIONAL: BR + v12-pool
     seeds-only k-NN residual head), L1 (physics alone), RB / RB3k (rebuild, 3 seeds each + ensemble)
  T3 spectrum -> map:   H3c (spectrum only), H3b (bridge + spectrum), LIB (library, spectrum-matched), RB, RB3k,
     and BR (seeds-only map) as reference
  T4 map -> spectrum:   H4c (map only), H4b (bridge + map), LIB (map-matched), RB, RB3k, BR reference
  T5 map -> wavelengths, T6 map -> phase difference:  H56c (map only), LIB (physics library), RB, RB3k
Every number in C0-C3 (v13_common), bootstrap 95% CIs (1,000 case resamples, same for every model), paired
differences vs RB (ensemble).  Calibration of the convention on P3k (in-distribution for the rebuild).
"""
import os, sys, json, time, math
import numpy as np
import torch

DRY = os.environ.get("MI_FINAL_DRYRUN") == "1"
if not DRY:
    os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v13_rebuild as RB
import v13_heads as HD
import v13_library as LB
import v9_common as C9
from v5_common import DEV

OUT = os.environ.get("MI_DRY_DIR") if DRY else os.path.join(V.V13, "final")
PARTS = ("test", "band", "P3k")
SPL = dict(test="val_nb", band="train", P3k="train") if DRY else dict(test="test", band="band", P3k="v13P")
CUT = dict(test=slice(None), band=slice(0, 24), P3k=slice(24, 324)) if DRY else dict(test=slice(None), band=slice(None), P3k=slice(None))
PAPER = dict(T1=(4.1, 2.6), T2=(8.1, 7.6), T3=(4.0, 3.9), T4=(0.9, 0.8), T5=(4.9, 15.4), T6=(7.3, 24.2))
BR_HEADS = LB.BR_HEADS


def heads_of(prefix):
    return sorted(f[:-5] for f in os.listdir(HD.HD) if f.startswith(prefix + "__") and f.endswith(".json"))


def stats(D, task, pred, lab):
    if task in ("T1", "T4"):
        return V.pc_spec(D, pred, lab["spec"])
    if task in ("T2", "T3"):
        return V.pc_map(D, pred, lab["map"])
    lam, dphi = V.seed_targets(D, lab["seeds"])
    if task == "T5":
        return V.pc_lam(pred["lam"], lam, D.K["lam_max"] - D.K["lam_min"])
    return V.pc_phi(pred["dphi"], dphi)


def knn_head(D, lib):
    """OPTIONAL BRk: seeds-only k-NN on the bridge's residuals over the v12 pool R (library entries that are not
    training cases carry the bridge at R's seeds).  Metric = v12's (canonical seeds scaled by the v11 floor
    sensitivities).  k from {5,10,20,40,80} on the last 1,500 R cases (by case index) with a 200-case gap."""
    from scipy.spatial import cKDTree
    fl = json.load(open(os.path.join(V.ROOT, "results_v11", "floor.json"), encoding="utf-8"))["floors"]["raw"]["radii"]["0.1nm_0.6rad"]
    sl, sp = math.sqrt(fl["c_lam"]), math.sqrt(fl["c_phi"])
    feat = lambda s: (lambda c: np.concatenate([c[:, :2] * sl, np.cos(c[:, 2:]) * sp, np.sin(c[:, 2:]) * sp], 1))(V.canon(s))
    sel = ~lib["is_train"]; R = lib["idx"][sel]
    labR = V.labels(D, R, maps=True)
    rs = labR["spec"] - lib["spec"][sel]
    M = np.ones((len(R), 82, 82), np.float32); M[:, LB.IU[0], LB.IU[1]] = lib["mapu"][sel]; M[:, LB.IU[1], LB.IU[0]] = lib["mapu"][sel]
    rm = (labR["map"] - M)[:, LB.IU[0], LB.IU[1]]
    del M, labR
    F = feat(labR_seeds := np.asarray(D.ds.raw["seeds"][R]))
    o = np.argsort(R); va, tr = o[-1500:], o[:-1700]
    nb = cKDTree(F[tr]).query(F[va], 80)[1]
    ws, wm = 1 / rs[tr].var(0).sum(), 1 / rm[tr].var(0).sum()
    sc = {k: ws * ((rs[tr][nb[:, :k]].mean(1) - rs[va]) ** 2).sum() + wm * ((rm[tr][nb[:, :k]].mean(1) - rm[va]) ** 2).sum() for k in (5, 10, 20, 40, 80)}
    k = min(sc, key=sc.get)
    tree = cKDTree(F)
    return dict(tree=tree, feat=feat, rs=rs, rm=rm, k=int(k), scores={str(a): float(b) for a, b in sc.items()})


def knn_apply(H, seeds, ps, pm):
    nb = H["tree"].query(H["feat"](seeds), H["k"])[1]
    ps2 = ps + H["rs"][nb].mean(1)
    cu = H["rm"][nb].mean(1)
    pm2 = np.array(pm, dtype=np.float32, copy=True)
    pm2[:, LB.IU[0], LB.IU[1]] += cu; pm2[:, LB.IU[1], LB.IU[0]] += cu
    return ps2, np.clip(pm2, 0, 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, "DONE")
    if os.path.exists(done):
        print("final scoring already done; refusing to score test/band/P3k twice"); return
    t00 = time.time()
    D = V.get_data(); D.idx["v13P"] = D.idx["P3k"]
    import v9_bridge as BR
    lab = {}
    for p in PARTS:
        L_ = V.labels(D, D.idx[SPL[p]], maps=True)
        lab[p] = {k: v[CUT[p]] for k, v in L_.items()}
    res, pcs, failed = {}, {}, {}

    def put(task, model, part, pred, extra=None):
        pc = stats(D, task, pred, lab[part]); pcs[(task, model, part)] = pc
        r = dict(V.summarize(pc), ci95=V.bootstrap(pc), n=int(len(next(iter(pc.values())))))
        if extra:
            r.update(extra)
        res.setdefault(task, {}).setdefault(model, {})[part] = r
        np.savez_compressed(os.path.join(OUT, f"pc_{task}_{model}_{part}.npz"), **pc)

    def safe(label, fn):
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc()
            failed[label] = repr(e); print("FAILED", label, repr(e), flush=True)
        torch.cuda.empty_cache()

    lib = LB.load()

    # ---------------- bridge, physics, OPTIONAL k-NN (tasks 1, 2; BR also the reference in 3, 4)
    def bridge():
        H = None
        try:
            H = knn_head(D, lib); res["_knn"] = dict(k=H["k"], scores=H["scores"])
        except Exception as e:
            failed["BRk_build"] = repr(e)
        for p in PARTS:
            sp = 0; mp = 0
            for h in BR_HEADS:
                s, m = BR.predict(h, D, SPL[p]); sp = sp + s[CUT[p]] / len(BR_HEADS); mp = mp + m[CUT[p]] / len(BR_HEADS)
            for t, pr in (("T1", sp), ("T2", mp), ("T4", sp), ("T3", mp)):
                put(t, "BR", p, pr)
            if H is not None:
                s2, m2 = knn_apply(H, lab[p]["seeds"], sp, mp)
                put("T1", "BRk", p, s2); put("T2", "BRk", p, m2)
            c = C9.load_cache("L1_s0", SPL[p])
            put("T1", "L1", p, c["spec"][CUT[p]]); put("T2", "L1", p, c["map"][CUT[p]])
            print("bridge", p, flush=True)
    safe("bridge", bridge)

    # ---------------- rebuilds
    def rebuilds():
        for track, tag in (("rb", "RB"), ("3k", "RB3k")):
            for task, (kin, kout) in RB.SPEC.items():
                sfx = "P" if task.endswith("P") else ""                    # absolute-phase variant -> model tag RBP
                outs = {p: [] for p in PARTS}
                seeds = [s for s in range(3) if os.path.exists(os.path.join(RB.RB, RB.name(task, track, s) + ".pt"))]
                for s in seeds:
                    m = RB.load_model(task, track, s)
                    for p in PARTS:
                        y = RB.predict(m, RB.encode(D, kin, lab[p]).astype(np.float32)); outs[p].append(y)
                        for tt, pr in split_task(task, RB.decode(D, kout, y)):
                            put(tt, f"{tag}{sfx}_s{s}", p, pr)
                    del m; torch.cuda.empty_cache()
                if seeds:
                    for p in PARTS:
                        for tt, pr in split_task(task, RB.decode(D, kout, np.mean(outs[p], 0))):
                            put(tt, tag + sfx, p, pr, dict(seeds=seeds))
                print("rebuild", track, task, seeds, flush=True)
    safe("rebuilds", rebuilds)

    # ---------------- heads (tasks 3-6)
    def heads():
        for prefix, task in (("H3c", "T3"), ("H3b", "T3"), ("H4c", "T4"), ("H4b", "T4"), ("H56c", "T56")):
            names = heads_of(prefix)
            if not names:
                failed[prefix] = "no heads"; continue
            for p in PARTS:
                pr = np.mean([HD.predict(n, D, SPL[p])[CUT[p]] for n in names], 0)
                if task == "T56":
                    pr = dict(lam=pr[:, :2], dphi=np.arctan2(pr[:, 2], pr[:, 3]))
                for tt, x in split_task(task, pr):
                    put(tt, prefix, p, x, dict(n_heads=len(names)))
            print("heads", prefix, len(names), flush=True)
    safe("heads", heads)

    # ---------------- physics library (tasks 3-6)
    def library():
        kch = json.load(open(os.path.join(V.CA13, "library_k.json"), encoding="utf-8"))
        for task, tt in (("T56", "T56"), ("T4a", "T4"), ("T3a", "T3")):
            k = kch[task]["k"]
            for p in PARTS:
                est = LB.invert(lib, lab[p], task, k)[k]
                for t2, x in split_task(tt, est):
                    put(t2, "LIB", p, x, dict(k=k))
            print("library", task, k, flush=True)
    safe("library", library)

    # ---------------- paired differences vs the rebuild ensembles, calibration
    paired = {}
    for (task, model, part), pc in pcs.items():
        for ref in ("RB", "RB3k"):
            if model != ref and (task, ref, part) in pcs and not model.startswith(ref + "_"):
                try:
                    paired[f"{task}|{model}-{ref}|{part}"] = V.paired(pc, pcs[(task, ref, part)])
                except Exception as e:
                    failed[f"paired {task} {model}-{ref} {part}"] = repr(e)
    try:
        calib = calibrate(res)
    except Exception as e:
        calib = None; failed["calibrate"] = repr(e)
    meta = dict(started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t00)), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                minutes=(time.time() - t00) / 60, dry=DRY, failed=failed, n={p: int(len(lab[p]["idx"])) for p in PARTS}, paper=PAPER,
                factors=V.factors(D), constants=D.K)
    V.jdump(dict(meta=meta, results=res, paired=paired, calibration=calib), os.path.join(OUT, "results_final.json"))
    open(done, "w", encoding="utf-8").write(meta["finished"])
    print(f"FINAL done in {meta['minutes']:.1f} min; failed: {list(failed)}", flush=True)
    print(json.dumps(calib, indent=1)[:3000])


def split_task(task, pred):
    """A T56 prediction feeds tasks 5 and 6; T1P / T2P feed T1 / T2; others feed their own task."""
    if task == "T56":
        return [("T5", pred), ("T6", pred)]
    return [(task.rstrip("P"), pred)]


def calibrate(res, part="P3k"):
    """Rebuild (40k, mean of its single-seed networks, like the paper's single networks) vs the paper per convention:
    mean |log(ours / paper)| over the six 2-seed numbers."""
    out = {}
    for c in V.CONV:
        rows = {}
        for t, (pap, _) in PAPER.items():
            v = [res[t][m][part][c] for m in res.get(t, {}) if m.startswith("RB_s") and part in res[t][m]]
            if v:
                rows[t] = dict(rebuild=100 * float(np.mean(v)), paper=pap, ratio=100 * float(np.mean(v)) / pap)
        out[c] = dict(rows=rows, mean_abs_log_ratio=float(np.mean([abs(math.log(r["ratio"])) for r in rows.values()])) if rows else None)
    ok = {c: v["mean_abs_log_ratio"] for c, v in out.items() if v["mean_abs_log_ratio"] is not None}
    out["best"] = min(ok, key=ok.get) if ok else None
    return out


if __name__ == "__main__":
    main()
