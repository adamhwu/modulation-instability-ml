"""v6 FINAL: score the standard test set (200) and the band set (1,000) ONCE for every v6 model.

    python src/v6_final.py            # refuses to run twice (results_v6/final/DONE) unless --force
The only v6 code that reads test / band labels.
  * v5 controls (a), (b2), LL^T are NOT re-scored: their per-case statistics from the single v5 scoring
    (results_v5/final/percase_*.npz, same cases) are loaded for the tables and paired comparisons.
  * H0 = v5 (b2) seed s spectrum (cached, noise seed 2025, 1,024 shots) + v5 LL^T seed s map.
  * Bridges: physics statistics from the cache (test/band computed with noise seed 2025, 1,024 shots).
  * v6 physics runs: 1,024 shots, noise seed 2025, best-on-val state; joint runs also physics alone.
Writes results_v6/final/: percase_<tag>_<part>.npz, test_pred_<tag>.npz, results_final.json.
Dry run (no test/band labels): MI_FINAL_DRYRUN=1 -> val_nb in place of test, 24 training cases in
place of the band set (bridges and H0 use the train/val caches), 8 shots, output to MI_DRY_DIR.
"""
import os, sys, json, time, glob
import numpy as np
import torch

DRY = os.environ.get("MI_FINAL_DRYRUN") == "1"
if not DRY:
    os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v6_common as C6
from v6_common import V6, CK6, DEV
import train_v5 as T
import train_v6 as T6
import v5_ref as R
import v6_bridge as BR
from v5_final import score as _score_v5
import v5_final as F5

OUT = os.environ.get("MI_DRY_DIR") if DRY else os.path.join(V6, "final")
SHOTS = 8 if DRY else 1024
NOISE_SEED = 2025
SKIP = ("smoke", "pilot", "timing")
V5F = os.path.join(C.V5, "final")


def arm_of(name):
    return name.rsplit("_s", 1)[0] if "__" not in name else name.split("__")[0] + "__" + name.split("__")[1].rsplit("_s", 1)[0]


def score(tag, pspec, pmap, sets, mean, res, save_test=True, extra=None):
    F5.OUT = OUT
    _score_v5(tag, np.asarray(pspec), np.asarray(pmap), sets, mean, res, save_test, extra)


def cache_both(run, D):
    """Physics stats for [test, band] (dry run: [val_nb, first 24 train])."""
    if DRY:
        a, b = C6.load_cache(run, "val_nb"), C6.load_cache(run, "train")
        return np.concatenate([a["spec"], b["spec"][:24]]), np.concatenate([a["map"], b["map"][:24]])
    a, b = C6.load_cache(run, "test"), C6.load_cache(run, "band")
    assert np.array_equal(a["idx"], D.idx["test"]) and np.array_equal(b["idx"], D.idx["band"])
    return np.concatenate([a["spec"], b["spec"]]), np.concatenate([a["map"], b["map"]])


def cache_routes(run, D):
    """Per-route physics maps (n, 3, 82, 82) for [test, band] (dry run: [val_nb, first 24 train])."""
    parts = (("val_nb", None), ("train", 24)) if DRY else (("test", None), ("band", None))
    out = []
    for split, n in parts:
        z = np.load(C6.cache_path(run + "_routes", split))
        m = np.stack([z[f"map_R{r}"] for r in (1, 2, 3)], 1)
        out.append(m if n is None else m[:n])
    return np.concatenate(out)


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
    mean = D.train_mean("train")
    res, meta = {}, dict(shots=SHOTS, noise_seed=NOISE_SEED, n_test=int(len(te["idx"])), n_band=int(len(bd["idx"])), n_test_band=int(is_band.sum()),
                         started=time.strftime("%Y-%m-%d %H:%M:%S"), dry=DRY, failed={})
    n_te = len(te["idx"])
    # ---- v5 controls: per-case statistics from the single v5 scoring
    if not DRY:
        for tag in [f"{a}_s{s}" for a in ("a", "b2", "llt") for s in range(3)]:
            rec = dict(kind="v5", arm="v5_" + tag.rsplit("_s", 1)[0])
            for part in ("test", "band"):
                pc = dict(np.load(os.path.join(V5F, f"percase_{tag}_{part}.npz")))
                np.savez_compressed(os.path.join(OUT, f"percase_v5_{tag}_{part}.npz"), **pc)
                rec[part] = C.summarize(pc); rec[part]["ci95"] = C.bootstrap(pc)
                if part == "test":
                    rec["test_nonband"] = C.summarize(pc, ~is_band); rec["test_bandpart"] = C.summarize(pc, is_band)
            res["v5_" + tag] = rec
    # ---- LL^T predictions of the v5 references (needed for H0)
    llt = {}
    for s in range(3):
        ck = torch.load(os.path.join(C.CK5, f"ref_llt_s{s}.pt"), map_location=DEV, weights_only=False)
        net = R.build(False, D.torch("train")); net.load_state_dict(ck["state"]); net.eval()
        with torch.no_grad():
            ps, pm = net(R.make_x(seeds, idx, ck["mu"].to(DEV), ck["sd"].to(DEV)))
        llt[s] = (ps.cpu().numpy(), pm.cpu().numpy())
    # ---- H0: physics spectrum + LL^T map, no training
    for fam in ("b2", "a", "P", "PR", "J2", "S"):
        for s in range(3):
            if not os.path.exists(C6.cache_path(f"{fam}_s{s}", "test" if not DRY else "val_nb")):
                continue
            try:
                sp, _ = cache_both(f"{fam}_s{s}", D)
                score(f"H0__{fam}_s{s}", sp, llt[s][1], sets, mean, res, extra=dict(kind="H0", arm=f"H0__{fam}"))
            except Exception as e:
                meta["failed"][f"H0__{fam}_s{s}"] = repr(e)
    # ---- bridges
    for f in sorted(glob.glob(os.path.join(V6, "bridge", "*", "final.json"))):
        name = os.path.basename(os.path.dirname(f))
        if name.endswith("_smoke"):
            continue
        try:
            fin = json.load(open(f, encoding="utf-8"))
            ck = torch.load(os.path.join(CK6, f"bridge_{name}.pt"), map_location=DEV, weights_only=False)
            mode, kind = fin["variant"].split("_")
            sp, mp = cache_both(fin["physics"], D)
            sp, mp = torch.tensor(sp, device=DEV), torch.tensor(mp, device=DEV)
            mr = torch.tensor(cache_routes(fin["physics"], D), device=DEV) if mode == "sumR" else mp
            inp = BR.Inputs.__new__(BR.Inputs)
            inp.kind, inp.mu, inp.sd, inp.pm, inp.ps = kind, ck["mu"].to(DEV), ck["sd"].to(DEV), ck["pm"].to(DEV), ck["ps"].to(DEV)
            inp.pv = None if ck.get("pv") is None else ck["pv"].to(DEV)
            inp.pz_sd = None if ck.get("pz_sd") is None else ck["pz_sd"].to(DEV)
            net = BR.Bridge(BR.D_IN[kind], torch.zeros(82, 82, device=DEV), mode).to(DEV)
            net.load_state_dict(ck["state"]); net.eval()
            with torch.no_grad():
                o = net(inp(seeds, BR.phys_feats(sp, mp)), sp, mr)
            score(name, o["spec"].cpu().numpy(), o["map"].cpu().numpy(), sets, mean, res, extra=dict(kind="bridge", arm=arm_of(name)))
        except Exception as e:
            meta["failed"][name] = repr(e); print("FAILED", name, repr(e), flush=True)
    # ---- v6 physics runs
    for f in sorted(glob.glob(os.path.join(V6, "runs", "*", "final.json"))):
        name = os.path.basename(os.path.dirname(f))
        if name.startswith(SKIP) != DRY:
            continue
        try:
            fin = json.load(open(f, encoding="utf-8"))
            ck = torch.load(os.path.join(CK6, f"{name}_best.pt"), map_location=DEV, weights_only=False)
            model = T6.build_from_args(fin["args"], D)
            model.load_state_dict(ck["model"]); model.eval()
            t0 = time.time()
            p = T.predict(model, seeds, idx, SHOTS, NOISE_SEED, B=4, per_route=True)
            score(name, p["spec"], p["map"], sets, mean, res, extra=dict(kind="physics", arm=arm_of(name), seconds=time.time() - t0))
            if "routes" in p:
                for r, (sp, mp) in enumerate(p["routes"]):
                    score(f"{name}__R{r + 1}", sp, mp, sets, mean, res, save_test=False, extra=dict(kind="route", arm=arm_of(name) + f"__R{r + 1}"))
            if getattr(model, "bridge", None) is not None:
                model.bridge_on = False
                pp = T.predict(model, seeds, idx, SHOTS, NOISE_SEED, B=4)
                score(f"{name}__phys", pp["spec"], pp["map"], sets, mean, res, extra=dict(kind="physics_alone", arm=arm_of(name) + "__phys"))
            del model
        except Exception as e:
            meta["failed"][name] = repr(e); print("FAILED", name, repr(e), flush=True)
        torch.cuda.empty_cache()
    # ---- per-arm seed means and paired differences
    arms = {}
    for tag, rec in res.items():
        if "arm" in rec:
            arms.setdefault(rec["arm"], []).append(tag)

    def pcs(tag, part):
        return dict(np.load(os.path.join(OUT, f"percase_{tag}_{part}.npz")))
    agg = {}
    for arm, tags in arms.items():
        a = dict(models=tags, n_seeds=len(tags))
        for part in ("test", "band"):
            mp = C.mean_pc([pcs(t, part) for t in tags])
            a[part] = {k: float(np.mean([res[t][part][k] for t in tags])) for k in ("spec_rmse", "map_rmse", "spec_vrmse", "map_vrmse", "spec_skill", "map_skill", "map_valid_frac")}
            a[part]["seed_sd"] = {k: float(np.std([res[t][part][k] for t in tags], ddof=1)) if len(tags) > 1 else None for k in ("spec_rmse", "map_rmse")}
            a[part]["ci95_seedmean"] = C.bootstrap(mp)
        for part in ("test_nonband", "test_bandpart"):
            a[part] = {k: float(np.mean([res[t][part][k] for t in tags])) for k in ("spec_rmse", "map_rmse", "map_skill")}
        agg[arm] = a
    paired = {}
    bases = [b for b in ("v5_llt", "v5_b2", "v5_a", "H0__b2") if b in agg]
    for arm in agg:
        for base in bases:
            if base == arm:
                continue
            for part in ("test", "band"):
                pa = C.mean_pc([pcs(t, part) for t in arms[arm]]); pb = C.mean_pc([pcs(t, part) for t in arms[base]])
                paired[f"{arm}_minus_{base}_{part}"] = dict(map=C.paired_boot(pa, pb, "map_mse"), spec=C.paired_boot(pa, pb, "spec_mse"))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); meta["minutes"] = (time.time() - t00) / 60
    C.jdump(dict(meta=meta, models=res, arms=agg, paired=paired), os.path.join(OUT, "results_final.json"))
    open(done, "w", encoding="utf-8").write(meta["finished"])
    print(f"FINAL scoring done: {len(res)} entries in {meta['minutes']:.1f} min; failed: {list(meta['failed'])}", flush=True)


if __name__ == "__main__":
    main()
