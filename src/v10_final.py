"""v10 FINAL: score the standard test set (200) and the band set (1,000) ONCE.

    python src/v10_final.py          # refuses to run twice (results_v10/final/DONE)
The only v10 code that reads test / band labels.  Models from results_v10/final_models.json:
  v10:     [run names in results_v10/runs]   1,024 shots, noise seed 2025, best-on-val state
           (latent runs: seeds-only = mean over 8 prior draws; '<name>__diag' = encoder on the measured spectrum)
  v7:      [run names in results_v7/runs]    (S1c control and v9 L1): label-free caches at 1,024 shots, seed 2025
  bridges: {label: [head names]}             v9 bridge heads, ensemble = mean of the heads
  + the v5 LL^T reference (3 seeds), same code path.
Raw RMSE, map skill, VRMSE, validity, bootstrap 95% CIs, paired differences vs S1c, B and v9 L1.
Dry run (no test/band labels): MI_FINAL_DRYRUN=1 -> val_nb for test, 24 training cases for band, 64 shots.
"""
import os, sys, json, time
import numpy as np
import torch

DRY = os.environ.get("MI_FINAL_DRYRUN") == "1" or "--dry" in sys.argv
if not DRY:
    os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
import v9_common as C9
import v9_bridge as BR
import v5_ref as R
import v10_model as M
from v5_common import DEV, ROOT

V10 = os.path.join(ROOT, "results_v10")
OUT = (os.environ.get("MI_DRY_DIR") or os.path.join(V10, "final_dryrun")) if DRY else os.path.join(V10, "final")
SPL = dict(test="val_nb", band="train") if DRY else dict(test="test", band="band")
NB = 24
SHOTS = 64 if DRY else 1024
SEED = 2025


def cut(x, part):
    return x[:NB] if (DRY and part == "band") else x


def load_v10(name, D):
    fin = json.load(open(os.path.join(V10, "runs", name, "final.json"), encoding="utf-8"))
    model = M.build(D, fin["spec"], fin["init"], fin["src"])
    model.load_state_dict(torch.load(os.path.join(V10, "checkpoints", f"{name}_best.pt"), map_location=DEV, weights_only=False)["model"])
    model.eval()
    return model, fin


def main():
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, "DONE")
    if os.path.exists(done):
        print("final scoring already done; refusing to score test/band twice"); return
    t00 = time.time()
    D = C.V5Data(); mean = D.train_mean("train"); mu = np.asarray(mean["map"], dtype=np.float64)
    tgt = {p: {k: cut(v, p) for k, v in D.arrays(SPL[p]).items()} for p in ("test", "band")}
    inp = {p: {k: cut(v, p) for k, v in D.torch_inputs(SPL[p]).items()} for p in ("test", "band")}
    is_band = (np.arange(len(tgt["test"]["idx"])) % 3 == 0) if DRY else D.is_band[tgt["test"]["idx"]]
    cfg = json.load(open(os.path.join(V10, "final_models.json"), encoding="utf-8"))
    res, pcs, failed = {}, {}, {}

    def score(tag, preds, kind, arm, extra=None):
        rec = dict(kind=kind, arm=arm, **(extra or {}))
        for part in ("test", "band"):
            ps, pm = preds[part]
            pc = C9.per_case_all(ps, pm, tgt[part], mean)
            np.savez_compressed(os.path.join(OUT, f"percase_{tag}_{part}.npz"), **pc)
            pcs[(tag, part)] = pc
            m = C9.summarize_all(pc); m["pattern_corr"] = C9.pattern(pm, tgt[part]["map"], mu); m["ci95"] = C.bootstrap(pc)
            rec[part] = m
            if part == "test":
                rec["test_nonband"] = C9.summarize_all(pc, ~is_band); rec["test_bandpart"] = C9.summarize_all(pc, is_band)
                np.savez_compressed(os.path.join(OUT, f"test_pred_{tag}.npz"), spec=np.asarray(ps, dtype=np.float32), map=np.asarray(pm, dtype=np.float16))
        res[tag] = rec
        t, b = rec["test"], rec["band"]
        print(f"{tag:34s} test {t['spec_rmse']:.4f} / {t['map_rmse']:.4f} skill {t['map_skill']:+.3f} | band {b['spec_rmse']:.4f} / {b['map_rmse']:.4f} skill {b['map_skill']:+.3f}", flush=True)

    for name in cfg.get("v10", []):
        try:
            model, fin = load_v10(name, D)
            ex = dict(params=fin["params"], gflops_per_case=fin["gflops_per_case"], sec_per_step=fin["sec_per_step"])
            pr, prd = {}, {}
            for part in ("test", "band"):
                s_, i_ = inp[part]["seeds"], inp[part]["idx"]
                if fin["spec"].get("latent"):
                    g = torch.Generator().manual_seed(SEED + 77); P_s, P_m = [], []
                    for k in range(8):
                        zz = torch.randn(s_.shape[0], 3, generator=g).to(DEV) * model.lat_sd
                        a_, b_ = C7.predict(model, s_, i_, max(SHOTS // 8, 8), SEED + k, z=zz); P_s.append(a_); P_m.append(b_)
                    pr[part] = (np.mean(P_s, 0), np.mean(P_m, 0))
                    with torch.no_grad():
                        zd, _, _ = model.encode(torch.as_tensor(tgt[part]["spec"], dtype=torch.float32, device=DEV), sample=False)
                    prd[part] = C7.predict(model, s_, i_, SHOTS, SEED, z=zd)
                else:
                    pr[part] = C7.predict(model, s_, i_, SHOTS, SEED)
            score(name, pr, "v10", name, ex)
            if prd:
                score(name + "__diag", prd, "v10_diagnostic", name + "__diag", ex)
            del model; torch.cuda.empty_cache()
        except Exception as e:
            failed[name] = repr(e); print("FAILED", name, repr(e), flush=True)
    for name in cfg.get("v7", []):
        try:
            if not DRY:
                C9.cache_run(name, D, splits=("test", "band"))
            pr = {}
            for part in ("test", "band"):
                c = C9.load_cache(name, SPL[part]); assert np.array_equal(cut(c["idx"], part), tgt[part]["idx"])
                pr[part] = (cut(c["spec"], part), cut(c["map"], part))
            ex = cfg.get("v7_extra", {}).get(name, {})
            score(name, pr, "v7_physics", name, ex)
        except Exception as e:
            failed[name] = repr(e); print("FAILED", name, repr(e), flush=True)
    for label, heads in cfg.get("bridges", {}).items():
        try:
            allp = {part: [] for part in ("test", "band")}
            for h in heads:
                for part in ("test", "band"):
                    s, m = BR.predict(h, D, SPL[part]); allp[part].append((cut(s, part), cut(m, part)))
            score(label, {part: (np.mean([p[0] for p in allp[part]], 0), np.mean([p[1] for p in allp[part]], 0)) for part in allp}, "bridge_ensemble", label)
        except Exception as e:
            failed[label] = repr(e); print("FAILED", label, repr(e), flush=True)
    try:
        for s in range(3):
            ck = torch.load(os.path.join(C.CK5, f"ref_llt_s{s}.pt"), map_location=DEV, weights_only=False)
            net = R.build(False, D.torch("train")); net.load_state_dict(ck["state"]); net.eval()
            pr = {}
            for part in ("test", "band"):
                with torch.no_grad():
                    a, b = net(R.make_x(inp[part]["seeds"], inp[part]["idx"], ck["mu"].to(DEV), ck["sd"].to(DEV)))
                pr[part] = (a.cpu().numpy(), b.cpu().numpy())
            score(f"v5_llt_s{s}", pr, "llt", "v5_llt")
    except Exception as e:
        failed["v5_llt"] = repr(e); print("FAILED v5_llt", repr(e), flush=True)
    refs = {}
    for rn, tags in (("S1c", [cfg.get("S1c")]), ("B", [cfg.get("B")]), ("v9_L1", ["L1_s0"]), ("v5_llt", [f"v5_llt_s{s}" for s in range(3)])):
        tags = [t for t in tags if t and (t, "test") in pcs]
        if tags:
            refs[rn] = {part: C.mean_pc([pcs[(t, part)] for t in tags]) for part in ("test", "band")}
    paired = {}
    for tag in res:
        for rn, rp in refs.items():
            for part in ("test", "band"):
                paired[f"{tag}_minus_{rn}_{part}"] = dict(map=C.paired_boot(pcs[(tag, part)], rp[part], "map_mse"), spec=C.paired_boot(pcs[(tag, part)], rp[part], "spec_mse"))
    arms = {}
    for tag, rec in res.items():
        arms.setdefault(rec["arm"], []).append(tag)
    meta = dict(started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t00)), finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=(time.time() - t00) / 60, dry=DRY,
                failed=failed, shots=SHOTS, noise_seed=SEED, n_test=int(len(tgt["test"]["idx"])), n_band=int(len(tgt["band"]["idx"])))
    C.jdump(dict(meta=meta, models=res, paired=paired, config=cfg, arms=arms), os.path.join(OUT, "results_final.json"))
    open(done, "w", encoding="utf-8").write(meta["finished"])
    print(f"FINAL scoring done: {len(res)} entries in {meta['minutes']:.1f} min; failed: {list(failed)}", flush=True)


if __name__ == "__main__":
    main()
