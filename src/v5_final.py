"""v5 FINAL: score the standard test set (200) and the bonus band set (1,000) ONCE for every model.

    python src/v5_final.py            # refuses to run twice (results_v5/final/DONE) unless --force
The only v5 code that reads test / band labels.  Physics models: 1,024 Monte Carlo shots, noise
seed 2025.  Writes results_v5/final/: percase_<model>.npz (per-case statistics for every metric),
test_pred_<model>.npz (test predictions, float16), results_final.json (metrics + bootstrap 95%
intervals, 1,000 resamples; per-arm seed means; paired differences vs arm (a) and vs the LL^T
references).  Dry run (code check, no test/band labels): MI_FINAL_DRYRUN=1 -> non-band val in place
of test, 24 training cases in place of the band set, 8 shots, output to MI_DRY_DIR.
"""
import os, sys, json, time, glob
import numpy as np
import torch

DRY = os.environ.get("MI_FINAL_DRYRUN") == "1"
if not DRY:
    os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
from v5_common import V5, CK5, DEV
import train_v5 as T
import v5_ref as R

OUT = os.environ.get("MI_DRY_DIR") if DRY else os.path.join(V5, "final")
SHOTS = 8 if DRY else 1024
NOISE_SEED = 2025
SKIP = ("smoke", "pilot", "timing")


def arm_of(name):
    return name.rsplit("_s", 1)[0]


def score(tag, pspec, pmap, sets, mean, res, save_test=True, extra=None):
    """sets: dict(test=(arrays, n_first), band=...) with predictions concatenated test-first."""
    rec = dict(extra or {})
    n_te = len(sets["test"]["spec"])
    for part, sl in (("test", slice(0, n_te)), ("band", slice(n_te, None))):
        t = sets[part]
        pc = C.per_case(pspec[sl], pmap[sl], t["spec"], t["map"], mean["spec"], mean["map"])
        np.savez_compressed(os.path.join(OUT, f"percase_{tag}_{part}.npz"), **pc)
        rec[part] = C.summarize(pc); rec[part]["ci95"] = C.bootstrap(pc)
        if part == "test":
            ib = sets["test_is_band"]
            rec["test_nonband"] = C.summarize(pc, ~ib); rec["test_bandpart"] = C.summarize(pc, ib)
    if save_test:
        np.savez_compressed(os.path.join(OUT, f"test_pred_{tag}.npz"), spec=pspec[:n_te].astype(np.float32), map=pmap[:n_te].astype(np.float16))
    res[tag] = rec
    b, t = rec["band"], rec["test"]
    print(f"{tag:22s} test spec {t['spec_rmse']:.4f} map {t['map_rmse']:.4f} [{t['ci95']['map_rmse'][0]:.4f}, {t['ci95']['map_rmse'][1]:.4f}] skill {t['map_skill']:+.3f} "
          f"| band spec {b['spec_rmse']:.4f} map {b['map_rmse']:.4f} [{b['ci95']['map_rmse'][0]:.4f}, {b['ci95']['map_rmse'][1]:.4f}] skill {b['map_skill']:+.3f} valid {b['map_valid_frac']:.2f}", flush=True)


def main():
    done = os.path.join(OUT, "DONE")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(done) and "--force" not in sys.argv:
        print("final scoring already done; refusing to score test/band twice"); return
    t00 = time.time()
    D = C.V5Data()
    if DRY:
        te = D.arrays("val_nb"); tr_ = D.arrays("train"); bd = {k: v[:24] for k, v in tr_.items()}
        is_band = np.arange(len(te["idx"])) % 3 == 0
    else:
        te, bd = D.arrays("test"), D.arrays("band")
        is_band = D.is_band[te["idx"]]
    sets = dict(test=te, band=bd, test_is_band=is_band)
    seeds = torch.tensor(np.concatenate([te["seeds"], bd["seeds"]]), dtype=torch.float32, device=DEV)
    idx = torch.tensor(np.concatenate([te["idx"], bd["idx"]]), dtype=torch.float32, device=DEV)
    means = {k: D.train_mean(k) for k in ("train", "train300")}
    res, meta = {}, dict(shots=SHOTS, noise_seed=NOISE_SEED, n_test=int(len(te["idx"])), n_band=int(len(bd["idx"])),
                         n_test_band=int(is_band.sum()), started=time.strftime("%Y-%m-%d %H:%M:%S"), dry=DRY)
    n_all = len(seeds)
    # ---- train-mean predictors
    for k in ("train", "train300"):
        ps = np.repeat(means[k]["spec"][None], n_all, 0); pm = np.repeat(means[k]["map"][None], n_all, 0)
        score(f"mean_{k}", ps, pm, sets, means[k], res, save_test=False)
    # ---- LL^T references
    for f in sorted(glob.glob(os.path.join(V5, "ref", "*", "final.json"))):
        name = os.path.basename(os.path.dirname(f))
        ck = torch.load(os.path.join(CK5, f"ref_{name}.pt"), map_location=DEV, weights_only=False)
        tr = D.torch(ck.get("train", "train"))
        net = R.build(ck["drift"], tr); net.load_state_dict(ck["state"]); net.eval()
        with torch.no_grad():
            ps, pm = net(R.make_x(seeds, idx, ck["mu"].to(DEV), ck["sd"].to(DEV)))
        score(name, ps.cpu().numpy(), pm.cpu().numpy(), sets, means[ck.get("train", "train")], res, extra=dict(kind="ref", arm=arm_of(name)))
        del net
    # ---- physics runs
    for f in sorted(glob.glob(os.path.join(V5, "runs", "*", "final.json"))):
        name = os.path.basename(os.path.dirname(f))
        if name.startswith(SKIP) != DRY:                      # real run: skip pilots; dry run: ONLY pilots/smoke runs
            continue
        try:
            fin = json.load(open(f, encoding="utf-8"))
            ck = torch.load(os.path.join(CK5, f"{name}_best.pt"), map_location=DEV, weights_only=False)
            model = T.build(fin["arm"], D, ck.get("split_bounds") or None)
            model.load_state_dict(ck["model"]); model.eval()
            t0 = time.time()
            p = T.predict(model, seeds, idx, SHOTS, NOISE_SEED, B=4, per_route=True)
            trn = fin["args"].get("train", "train")
            score(name, p["spec"], p["map"], sets, means[trn], res, extra=dict(kind="physics", arm=arm_of(name), seconds=time.time() - t0))
            if "routes" in p:
                for r, (sp, mp) in enumerate(p["routes"]):
                    score(f"{name}__R{r + 1}", sp, mp, sets, means[trn], res, save_test=False, extra=dict(kind="route", arm=arm_of(name) + f"__R{r + 1}"))
            del model
        except Exception as e:                                # one broken model must not stop the single scoring pass
            meta.setdefault("failed", {})[name] = repr(e)
            print(f"FAILED {name}: {e!r}", flush=True)
        torch.cuda.empty_cache()
    # ---- per-arm seed means, intervals on the seed-averaged per-case error, paired differences
    arms = {}
    for tag, rec in res.items():
        if "arm" in rec:
            arms.setdefault(rec["arm"], []).append(tag)
    agg = {}
    for arm, tags in arms.items():
        a = dict(models=tags, n_seeds=len(tags))
        for part in ("test", "band"):
            pcs = [dict(np.load(os.path.join(OUT, f"percase_{t}_{part}.npz"))) for t in tags]
            mp = C.mean_pc(pcs)
            a[part] = {k: float(np.mean([res[t][part][k] for t in tags])) for k in ("spec_rmse", "map_rmse", "spec_vrmse", "map_vrmse", "spec_skill", "map_skill", "map_valid_frac")}
            a[part]["seed_sd"] = {k: float(np.std([res[t][part][k] for t in tags], ddof=1)) if len(tags) > 1 else None for k in ("spec_rmse", "map_rmse")}
            a[part]["ci95_seedmean"] = C.bootstrap(mp)
        for part in ("test_nonband", "test_bandpart"):
            a[part] = {k: float(np.mean([res[t][part][k] for t in tags])) for k in ("spec_rmse", "map_rmse", "map_skill")}
        agg[arm] = a

    def pc_arm(arm, part):
        return C.mean_pc([dict(np.load(os.path.join(OUT, f"percase_{t}_{part}.npz"))) for t in arms[arm]])
    paired = {}
    for arm in agg:
        for base in ("a", "llt", "llt_drift", "b1", "b2", "a300", "llt_train300"):
            if base in agg and base != arm:
                for part in ("test", "band"):
                    pa, pb = pc_arm(arm, part), pc_arm(base, part)
                    paired[f"{arm}_minus_{base}_{part}"] = dict(map=C.paired_boot(pa, pb, "map_mse"), spec=C.paired_boot(pa, pb, "spec_mse"))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); meta["minutes"] = (time.time() - t00) / 60
    C.jdump(dict(meta=meta, models=res, arms=agg, paired=paired), os.path.join(OUT, "results_final.json"))
    open(done, "w", encoding="utf-8").write(meta["finished"])
    print(f"FINAL scoring done: {len(res)} entries in {meta['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
