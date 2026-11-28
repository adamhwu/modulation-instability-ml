"""v7 FINAL: score the standard test set (200) and the band set (1,000) ONCE for every v7 model.

    python src/v7_final.py            # refuses to run twice (results_v7/final/DONE) unless --force
The only v7 code that reads test / band labels.
  * BASE (v6 pooled-shots network, seed 0) at nominal inputs, re-scored with the v7 code path;
    `S1cond` = BASE with the S1 input condition, only when S1 adopted one (otherwise identical to BASE).
  * every S2 / S3 run in results_v7/runs (best-on-val state), 1,024 shots, noise seed 2025.
  * latent model (F): `<name>` = seeds-only mode (8 prior draws x 128 shots); `<name>__diag` =
    diagnostic mode (latents from the encoder, which reads the case's MEASURED mean spectrum).
  * v5 LL^T reference: per-case statistics from the single v5 scoring (same cases), not re-scored.
Dry run (no test/band labels): MI_FINAL_DRYRUN=1 -> val_nb in place of test, 24 training cases in
place of the band set, 16 shots, output to MI_DRY_DIR.
"""
import os, sys, json, time, glob
import numpy as np
import torch

DRY = os.environ.get("MI_FINAL_DRYRUN") == "1"
if not DRY:
    os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
from v7_common import V7, CK7, DEV
import v5_final as F5
import train_v7 as T7

OUT = os.environ.get("MI_DRY_DIR") if DRY else os.path.join(V7, "final")
SHOTS = 16 if DRY else 1024
NOISE_SEED = 2025
V5F = os.path.join(C.V5, "final")
KEYS = ("spec_rmse", "map_rmse", "spec_vrmse", "map_vrmse", "spec_skill", "map_skill", "map_valid_frac")


def main():
    done = os.path.join(OUT, "DONE")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(done) and "--force" not in sys.argv:
        print("final scoring already done; refusing to score test/band twice"); return
    F5.OUT = OUT
    t00 = time.time()
    D = C.V5Data()
    if DRY:
        te = D.arrays("val_nb"); tr_ = D.arrays("train"); bd = {k: v[:24] for k, v in tr_.items()}
        is_band = np.arange(len(te["idx"])) % 3 == 0
    else:
        te, bd = D.arrays("test"), D.arrays("band")
        is_band = D.is_band[te["idx"]]
    sets = dict(test=te, band=bd, test_is_band=is_band)
    n_te = len(te["idx"])
    seeds = torch.tensor(np.concatenate([te["seeds"], bd["seeds"]]), dtype=torch.float32, device=DEV)
    idx = torch.tensor(np.concatenate([te["idx"], bd["idx"]]), dtype=torch.float32, device=DEV)
    spec_meas = torch.tensor(np.concatenate([te["spec"], bd["spec"]]), dtype=torch.float32, device=DEV)
    mean = D.train_mean("train")
    res, meta = {}, dict(shots=SHOTS, noise_seed=NOISE_SEED, n_test=int(n_te), n_band=int(len(bd["idx"])), n_test_band=int(is_band.sum()),
                         started=time.strftime("%Y-%m-%d %H:%M:%S"), dry=DRY, failed={})
    meta["data_case_std"] = dict(test=C7.case_std(te["map"]), band=C7.case_std(bd["map"]))

    def score(tag, ps, pm, extra):
        extra = dict(extra, case_std=dict(test=C7.case_std(pm[:n_te]), band=C7.case_std(pm[n_te:])))
        F5.score(tag, np.asarray(ps), np.asarray(pm), sets, mean, res, True, extra)

    # ---- v5 LL^T reference: per-case statistics from the single v5 scoring
    if not DRY:
        for s in range(3):
            rec = dict(kind="v5", arm="v5_llt")
            for part in ("test", "band"):
                pc = dict(np.load(os.path.join(V5F, f"percase_llt_s{s}_{part}.npz")))
                np.savez_compressed(os.path.join(OUT, f"percase_v5_llt_s{s}_{part}.npz"), **pc)
                rec[part] = C.summarize(pc); rec[part]["ci95"] = C.bootstrap(pc)
                if part == "test":
                    rec["test_nonband"] = C.summarize(pc, ~is_band); rec["test_bandpart"] = C.summarize(pc, is_band)
            res[f"v5_llt_s{s}"] = rec
    # ---- BASE and the S1 input condition alone
    cond_rec = json.load(open(C7.COND_FILE, encoding="utf-8")) if os.path.exists(C7.COND_FILE) else dict(adopted=False)
    jobs = [("BASE", dict(C7.NOMINAL))]
    if cond_rec.get("adopted"):
        jobs.append(("S1cond", C7.load_cond()))
    for tag, cond in jobs:
        try:
            t0 = time.time()
            model = C7.build_v7(D, cond=cond); model.eval()
            ps, pm = C7.predict(model, seeds, idx, SHOTS, NOISE_SEED)
            score(tag, ps, pm, dict(kind="base", arm=tag, cond=cond, seconds=time.time() - t0))
            del model
        except Exception as e:
            meta["failed"][tag] = repr(e); print("FAILED", tag, repr(e), flush=True)
    # ---- S2 / S3 runs
    for f in sorted(glob.glob(os.path.join(V7, "runs", "*", "final.json"))):
        name = os.path.basename(os.path.dirname(f))
        if name.startswith("smoke") != DRY:
            continue
        only = os.environ.get("MI_FINAL_ONLY")
        if only and name not in only.split(","):
            meta.setdefault("not_scored_for_time", []).append(name); continue
        try:
            fin = json.load(open(f, encoding="utf-8"))
            if fin["best_step"] == 0 and fin["arm"] not in ("E", "F", "F2") and not fin["args"].get("init") and not DRY:
                meta.setdefault("identical_to_BASE", []).append(name); continue      # kept state = the starting BASE state
            ck = torch.load(os.path.join(CK7, f"{name}_best.pt"), map_location=DEV, weights_only=False)
            model = T7.build(fin["args"], D)
            model.load_state_dict(ck["model"]); model.eval()
            arm = name.rsplit("_s", 1)[0]
            t0 = time.time()
            if model.latent_on:
                ps, pm = C7.predict_prior(model, seeds, idx, max(SHOTS, 64), NOISE_SEED)
                score(name, ps, pm, dict(kind="latent_seeds_only", arm=arm, seconds=time.time() - t0))
                if os.environ.get("MI_FINAL_NODIAG") == "1":
                    meta.setdefault("diagnostic_not_scored", []).append(name); del model; continue
                t0 = time.time()
                ps, pm, zs = C7.predict_enc(model, seeds, idx, spec_meas, SHOTS, NOISE_SEED)
                score(name + "__diag", ps, pm, dict(kind="latent_diagnostic", arm=arm + "__diag", seconds=time.time() - t0))
                np.savez_compressed(os.path.join(OUT, f"latents_{name}.npz"), z_std=zs, idx=idx.cpu().numpy(), seeds=seeds.cpu().numpy(), n_test=n_te)
            else:
                ps, pm = C7.predict(model, seeds, idx, SHOTS, NOISE_SEED)
                score(name, ps, pm, dict(kind="physics", arm=arm, seconds=time.time() - t0))
            del model
        except Exception as e:
            meta["failed"][name] = repr(e); print("FAILED", name, repr(e), flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # ---- per-arm seed means and paired differences
    arms = {}
    for tag, rec in res.items():
        arms.setdefault(rec["arm"], []).append(tag)

    def pcs(tag, part):
        return dict(np.load(os.path.join(OUT, f"percase_{tag}_{part}.npz")))
    agg = {}
    for arm, tags in arms.items():
        a = dict(models=tags, n_seeds=len(tags))
        for part in ("test", "band"):
            mp = C.mean_pc([pcs(t, part) for t in tags])
            a[part] = {k: float(np.mean([res[t][part][k] for t in tags])) for k in KEYS}
            a[part]["seed_sd"] = {k: float(np.std([res[t][part][k] for t in tags], ddof=1)) if len(tags) > 1 else None for k in ("spec_rmse", "map_rmse")}
            a[part]["ci95_seedmean"] = C.bootstrap(mp)
            if "case_std" in res[tags[0]]:
                a[part]["case_std"] = float(np.mean([res[t]["case_std"][part] for t in tags]))
        for part in ("test_nonband", "test_bandpart"):
            a[part] = {k: float(np.mean([res[t][part][k] for t in tags])) for k in ("spec_rmse", "map_rmse", "map_skill")}
        agg[arm] = a
    paired = {}
    for tag in res:                               # every single model vs BASE (seed 0) and vs the LL^T seed mean
        for base in ("BASE", "v5_llt"):
            if base not in agg or tag in arms.get(base, []):
                continue
            for part in ("test", "band"):
                pa = pcs(tag, part); pb = C.mean_pc([pcs(t, part) for t in arms[base]])
                paired[f"{tag}_minus_{base}_{part}"] = dict(map=C.paired_boot(pa, pb, "map_mse"), spec=C.paired_boot(pa, pb, "spec_mse"))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); meta["minutes"] = (time.time() - t00) / 60
    C.jdump(dict(meta=meta, models=res, arms=agg, paired=paired, input_condition=cond_rec), os.path.join(OUT, "results_final.json"))
    open(done, "w", encoding="utf-8").write(meta["finished"])
    print(f"FINAL scoring done: {len(res)} entries in {meta['minutes']:.1f} min; failed: {list(meta['failed'])}", flush=True)


if __name__ == "__main__":
    main()
