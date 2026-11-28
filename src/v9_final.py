"""v9 FINAL: score the standard test set (200) and the band set (1,000) ONCE for every v9 model.

    python src/v9_final.py           # refuses to run twice (results_v9/final/DONE)
The only v9 code that reads test / band labels.  Models are listed in results_v9/final_models.json:
  physics: [run names]  (v7/v8/v9 format; predictions = cache at 1,024 shots, noise seed 2025; P_s0 = v6 cache)
  bridges: {label: [head names]}   -> every head, and the ensemble (mean spectrum, mean map) per label
Also scored with the same code: the v5 LL^T reference (3 seeds + ensemble).  The v6 bridge
(sum_seeds on P_s0..2) is read from its single v6 scoring (raw per-case statistics) for the paired differences.
Every model: raw and offset-aligned RMSE, map skill, VRMSE, validity, pattern correlation, bootstrap 95% CIs,
paired differences vs the v6 bridge, the v5 LL^T and J_s0.
Dry run (no test/band labels): MI_FINAL_DRYRUN=1 -> val_nb in place of test, 24 training cases in place of band.
"""
import os, sys, json, time
import numpy as np
import torch

DRY = os.environ.get("MI_FINAL_DRYRUN") == "1"
if not DRY:
    os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v6_common as C6
import v9_common as C9
import v9_bridge as BR
import v5_ref as R
from v9_common import V9, DEV

OUT = os.environ.get("MI_DRY_DIR") if DRY else os.path.join(V9, "final")
SPL = dict(test="val_nb", band="train") if DRY else dict(test="test", band="band")
NB = 24


def cut(x, part):
    return x[:NB] if (DRY and part == "band") else x


def main():
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, "DONE")
    if os.path.exists(done):
        print("final scoring already done; refusing to score test/band twice"); return
    t00 = time.time()
    D = C.V5Data(); mean = D.train_mean("train"); mu = np.asarray(mean["map"], dtype=np.float64)
    tgt = {p: {k: cut(v, p) for k, v in D.arrays(SPL[p]).items()} for p in ("test", "band")}
    is_band = (np.arange(len(tgt["test"]["idx"])) % 3 == 0) if DRY else D.is_band[tgt["test"]["idx"]]
    cfg = json.load(open(os.path.join(V9, "final_models.json"), encoding="utf-8"))
    res, pcs, failed = {}, {}, {}

    def score(tag, preds, kind, arm):
        rec = dict(kind=kind, arm=arm)
        for part in ("test", "band"):
            ps, pm = preds[part]
            pc = C9.per_case_all(ps, pm, tgt[part], mean)
            np.savez_compressed(os.path.join(OUT, f"percase_{tag}_{part}.npz"), **pc)
            pcs[(tag, part)] = pc
            m = C9.summarize_all(pc); m["pattern_corr"] = C9.pattern(pm, tgt[part]["map"], mu)
            m["ci95"] = C.bootstrap(pc); m["ci95_aligned"] = C.bootstrap({k[3:]: v for k, v in pc.items() if k.startswith("al_")})
            rec[part] = m
            if part == "test":
                rec["test_nonband"] = C9.summarize_all(pc, ~is_band); rec["test_bandpart"] = C9.summarize_all(pc, is_band)
                np.savez_compressed(os.path.join(OUT, f"test_pred_{tag}.npz"), spec=np.asarray(ps, dtype=np.float32), map=np.asarray(pm, dtype=np.float16))
        res[tag] = rec
        t, b = rec["test"], rec["band"]
        print(f"{tag:40s} test {t['spec_rmse']:.4f} / {t['map_rmse']:.4f} (aligned {t['al_spec_rmse']:.4f} / {t['al_map_rmse']:.4f}) skill {t['map_skill']:+.3f} "
              f"| band {b['spec_rmse']:.4f} / {b['map_rmse']:.4f} (aligned {b['al_spec_rmse']:.4f} / {b['al_map_rmse']:.4f}) skill {b['map_skill']:+.3f}", flush=True)

    # ---- physics runs (predictions from the label-free caches)
    for name in cfg.get("physics", []):
        try:
            if name != "P_s0" and not DRY:
                C9.cache_run(name, D, splits=("test", "band"))
            pr = {}
            for part in ("test", "band"):
                c = C9.load_cache(name, SPL[part]); assert np.array_equal(cut(c["idx"], part), tgt[part]["idx"])
                pr[part] = (cut(c["spec"], part), cut(c["map"], part))
            score(name, pr, "physics", name.rsplit("_s", 1)[0])
        except Exception as e:
            failed[name] = repr(e); print("FAILED", name, repr(e), flush=True)
        torch.cuda.empty_cache()
    head_preds = {}
    # ---- bridges: every head and the ensemble
    for label, heads in cfg.get("bridges", {}).items():
        try:
            allp = {part: [] for part in ("test", "band")}
            for h in heads:
                pr = {}
                for part in ("test", "band"):
                    s, m = BR.predict(h, D, SPL[part]); pr[part] = (cut(s, part), cut(m, part)); allp[part].append(pr[part])
                score(h, pr, "bridge_head", label); head_preds[h] = pr
            if len(heads) > 1:
                score(label + "__ens", {part: (np.mean([p[0] for p in allp[part]], 0), np.mean([p[1] for p in allp[part]], 0)) for part in allp}, "bridge_ensemble", label + "__ens")
        except Exception as e:
            failed[label] = repr(e); print("FAILED", label, repr(e), flush=True)
    # ---- ensembles over heads of several configurations (chosen on val)
    for label, heads in cfg.get("ensembles", {}).items():
        try:
            score(label + "__ens", {part: (np.mean([head_preds[h][part][0] for h in heads], 0), np.mean([head_preds[h][part][1] for h in heads], 0)) for part in ("test", "band")}, "bridge_ensemble", label + "__ens")
        except Exception as e:
            failed[label] = repr(e); print("FAILED", label, repr(e), flush=True)
    # ---- v5 LL^T reference, same code path
    try:
        allp = {part: [] for part in ("test", "band")}
        for s in range(3):
            ck = torch.load(os.path.join(C.CK5, f"ref_llt_s{s}.pt"), map_location=DEV, weights_only=False)
            net = R.build(False, D.torch("train")); net.load_state_dict(ck["state"]); net.eval()
            pr = {}
            for part in ("test", "band"):
                inp = D.torch_inputs(SPL[part])
                with torch.no_grad():
                    a, b = net(R.make_x(inp["seeds"], inp["idx"], ck["mu"].to(DEV), ck["sd"].to(DEV)))
                pr[part] = (cut(a.cpu().numpy(), part), cut(b.cpu().numpy(), part)); allp[part].append(pr[part])
            score(f"v5_llt_s{s}", pr, "llt", "v5_llt")
        score("v5_llt__ens", {part: (np.mean([p[0] for p in allp[part]], 0), np.mean([p[1] for p in allp[part]], 0)) for part in allp}, "llt_ensemble", "v5_llt__ens")
    except Exception as e:
        failed["v5_llt"] = repr(e); print("FAILED v5_llt", repr(e), flush=True)
    # ---- arm means, paired differences
    arms = {}
    for tag, rec in res.items():
        arms.setdefault(rec["arm"], []).append(tag)
    KEYS = ("spec_rmse", "map_rmse", "al_spec_rmse", "al_map_rmse", "map_skill", "spec_skill", "map_vrmse", "map_valid_frac", "pattern_corr")
    agg = {a: dict(models=t, n=len(t), **{p: {k: float(np.mean([res[x][p][k] for x in t])) for k in KEYS} for p in ("test", "band")},
                   **{p: {k: float(np.mean([res[x][p][k] for x in t])) for k in ("spec_rmse", "map_rmse", "map_skill")} for p in ("test_nonband", "test_bandpart")}) for a, t in arms.items()}
    refs = {}
    if not DRY:
        V6F = os.path.join(C6.V6, "final")
        try:
            refs["v6_bridge"] = {part: C.mean_pc([dict(np.load(os.path.join(V6F, f"percase_sum_seeds__P_s{s}_{part}.npz"))) for s in range(3)]) for part in ("test", "band")}
        except Exception as e:
            failed["v6_bridge_ref"] = repr(e)
    if ("v5_llt_s0", "test") in pcs:
        refs["v5_llt"] = {part: C.mean_pc([{k: v for k, v in pcs[(f"v5_llt_s{s}", part)].items()} for s in range(3)]) for part in ("test", "band")}
    if ("J_s0", "test") in pcs:
        refs["J_s0"] = {part: pcs[("J_s0", part)] for part in ("test", "band")}
    paired = {}
    for tag in res:
        for rn, rp in refs.items():
            if tag == rn or res[tag]["arm"] == rn:
                continue
            for part in ("test", "band"):
                paired[f"{tag}_minus_{rn}_{part}"] = dict(map=C.paired_boot(pcs[(tag, part)], rp[part], "map_mse"), spec=C.paired_boot(pcs[(tag, part)], rp[part], "spec_mse"))
    if "v6_bridge" in refs:
        res["v6_bridge_ref"] = dict(kind="reference", arm="v6_bridge_ref", **{part: dict(C.summarize(refs["v6_bridge"][part]), ci95=C.bootstrap(refs["v6_bridge"][part])) for part in ("test", "band")})
    meta = dict(started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t00)), finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=(time.time() - t00) / 60, dry=DRY, failed=failed,
                n_test=int(len(tgt["test"]["idx"])), n_band=int(len(tgt["band"]["idx"])), shots=C6.SHOTS, noise_seed=C6.NOISE["test"])
    C.jdump(dict(meta=meta, models=res, arms=agg, paired=paired, config=cfg), os.path.join(OUT, "results_final.json"))
    open(done, "w", encoding="utf-8").write(meta["finished"])
    print(f"FINAL scoring done: {len(res)} entries in {meta['minutes']:.1f} min; failed: {list(failed)}", flush=True)


if __name__ == "__main__":
    main()
