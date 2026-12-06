"""v13 S5: the paper's 4-seed experiment, rebuild track only (there is no 4-seed physics model or bridge).

    python src/v13_s5.py inspect                          (print the h5 layout)
    python src/v13_s5.py prep                             (CPU: seeds/spectra cache, map memmap, sets, constants)
    python src/v13_s5.py train --task T1 --seeds 0        (GPU queue job)
    python src/v13_s5.py final                            (GPU queue job: scores P3k4 ONCE, writes s5_final.json)
Data: ANN_experimental_data_4_seeds.h5 (Zenodo record 15179897), same layout as the 2-seed file.
Sets (fixed seeds): P3k4 = 3,000 random cases (rng 1320), locked until 'final'; the rest is the rebuild set, a random
5% of it for early stopping (rng 1321).  No other selection is made, so no validation set is needed.
Encoding (paper Methods + SI Table S4): seeds ranked by wavelength; 16 values = 4 wavelengths min-max over the sampled
range + (sin+1)/2 and (cos+1)/2 of the 6 pairwise phase differences phi_j - phi_i (i < j, ranked order).
Spectra x (1 / dataset max) (C1 units); maps (rho+1)/2 as a 6,724-vector.  Widths = SI Table S4 IDs 12-16.
Training = the 2-seed rebuild recipe (src/v13_rebuild.py): Adam 1e-3, batch 256, plateau halving, stop after 25 flat
epochs, max 400.
Scoring = the 2-seed conventions C0-C3 (src/v13_common.py); wavelengths averaged over the 4 seeds, phase over the 6
pairs (and over the 3 adjacent pairs, as an extra), error / 180 deg (SI Table S3: 24.2% <-> 43.5 deg).
"""
import os, sys, time, json, argparse, itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V

H5 = os.environ.get("MI_H5_4", r"C:\Users\areeb\ml4sci_data\ANN_experimental_data_4_seeds.h5")
DD = r"C:\Users\areeb\ml4sci_data\v13_4seed"                       # outside OneDrive (maps memmap ~1.6 GB)
S5 = os.path.join(V.V13, "s5"); os.makedirs(S5, exist_ok=True)
SETS = os.path.join(S5, "sets_s5.npz")
SPEC = dict(T1=("seeds", "spec"), T2=("seeds", "map"), T3=("spec", "map"), T4=("map", "spec"), T56=("map", "seeds"))
WIDTH = dict(T2=(1024, 4096, 16384), T1=(512, 2048, 8192), T56=(16384, 4096, 512), T4=(16384, 4096, 1024), T3=(1024, 4096, 16384))
PAIRS = list(itertools.combinations(range(4), 2))                 # (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
ADJ = [PAIRS.index(p) for p in ((0, 1), (1, 2), (2, 3))]
PAPER4 = dict(T1=2.6, T2=7.6, T3=3.9, T4=0.8, T5=15.4, T6=24.2)


def _orient(a, n):
    a = np.asarray(a)
    if a.shape[0] == n:
        return a
    ax = [i for i, s in enumerate(a.shape) if s == n]
    return np.moveaxis(a, ax[-1], 0)


def inspect():
    import h5py
    with h5py.File(H5, "r") as f:
        f.visititems(lambda nm, o: print(nm, o.shape, o.dtype, o.chunks) if isinstance(o, h5py.Dataset) else None)
        sd = f["seed/Seed_parameters"][()]
        print("seed sample", np.asarray(sd)[..., :3] if sd.shape[-1] > 8 else np.asarray(sd)[:3])


def prep():
    import h5py
    os.makedirs(DD, exist_ok=True)
    t0 = time.time()
    with h5py.File(H5, "r") as f:
        sd = np.asarray(f["seed/Seed_parameters"][()]); n = max(sd.shape)
        seeds = _orient(sd, n).astype(np.float64)
        spec = _orient(f["spectrum/Spectrum_Intensity_avg"][()], n).astype(np.float64)
        dset = f["correlation/Correlation_Map"]
        print("map dataset", dset.shape, dset.dtype, flush=True)
        assert dset.shape == (82, 82, n), dset.shape
        mp = np.lib.format.open_memmap(os.path.join(DD, "maps_r.tmp.npy"), mode="w+", dtype=np.float32, shape=(n, 82, 82))
        mn, mx = 1.0, -1.0
        for a in range(82):
            slab = np.asarray(dset[a, :, :], dtype=np.float32)          # (82, n)
            mp[:, :, a] = slab.T; mn = min(mn, float(slab.min())); mx = max(mx, float(slab.max()))
        mp.flush(); del mp
    os.replace(os.path.join(DD, "maps_r.tmp.npy"), os.path.join(DD, "maps_r.npy"))
    np.save(os.path.join(DD, "seeds.npy"), seeds); np.save(os.path.join(DD, "spec.npy"), spec)
    lam = seeds[:, :4]; ph = seeds[:, 4:]
    print("seeds", seeds.shape, "lam range", lam.min(), lam.max(), "phase range", ph.min(), ph.max(), flush=True)
    perm = np.random.default_rng(1320).permutation(n)
    P3k4 = np.sort(perm[:3000]); rest = perm[3000:]
    n_es = int(round(0.05 * len(rest))); es, fit = np.sort(rest[:n_es]), np.sort(rest[n_es:])
    peaks = spec[fit].max(1)
    np.savez(SETS, P3k4=P3k4, fit=fit, es=es, spec_gmax=spec.max(), spec_gmin=spec.min(), map_min=(mn + 1) / 2, map_max=(mx + 1) / 2,
             lam_min=lam.min(), lam_max=lam.max(), spec_norm=np.percentile(peaks, 99))
    print(f"prep: {n} cases; P3k4 3000, fit {len(fit)}, es {len(es)}; {(time.time() - t0) / 60:.1f} min", flush=True)


class D4:
    """Minimal data object for the v13 metric helpers (D.K constants) + label access with the P3k4 lock."""

    def __init__(self):
        s = np.load(SETS)
        self.idx = {k: s[k] for k in ("P3k4", "fit", "es")}
        self.K = {k: float(s[k]) for k in ("spec_gmax", "spec_gmin", "map_min", "map_max", "lam_min", "lam_max", "spec_norm")}
        self.seeds = np.load(os.path.join(DD, "seeds.npy")); self.spec = np.load(os.path.join(DD, "spec.npy"))
        self.maps = np.load(os.path.join(DD, "maps_r.npy"), mmap_mode="r")

    def labels(self, idx, maps=True, out=None):
        idx = np.asarray(idx)
        if os.environ.get("MI_TEST_UNLOCK") != "1" and np.isin(idx, self.idx["P3k4"]).any():
            raise RuntimeError("P3k4 labels are locked until the final evaluation")
        r = dict(idx=idx, seeds=self.seeds[idx], spec=self.spec[idx] / self.K["spec_norm"])
        if maps:
            mp = np.empty((len(idx), 82, 82), np.float32) if out is None else out
            o = np.argsort(idx)
            for a in range(0, len(idx), 2000):
                sl = o[a:a + 2000]; mp[sl] = self.maps[idx[sl]]
            mp += 1.0; mp /= 2.0
            r["map"] = mp
        return r


def seed_targets(D, seeds):
    """-> lam (n,4) ranked + normalised, dphi (n,6) radians (pairwise, ranked order)."""
    sd = np.asarray(seeds, dtype=np.float64)
    o = np.argsort(sd[:, :4], 1)
    lam = np.take_along_axis(sd[:, :4], o, 1); ph = np.take_along_axis(sd[:, 4:8], o, 1)
    lamn = (lam - D.K["lam_min"]) / (D.K["lam_max"] - D.K["lam_min"])
    dphi = np.stack([V.wrap(ph[:, j] - ph[:, i]) for i, j in PAIRS], 1)
    return lamn, dphi


def encode(D, kind, lab):
    if kind == "seeds":
        lam, dphi = seed_targets(D, lab["seeds"])
        return np.concatenate([lam, (np.sin(dphi) + 1) / 2, (np.cos(dphi) + 1) / 2], 1)
    if kind == "spec":
        return lab["spec"] * V.factors(D)["f1"]
    return lab["map"].reshape(len(lab["map"]), -1)


def decode(D, kind, y):
    y = np.asarray(y, dtype=np.float64)
    if kind == "spec":
        return y / V.factors(D)["f1"]
    if kind == "map":
        return y.reshape(len(y), 82, 82).astype(np.float32)
    return dict(lam=y[:, :4], dphi=np.arctan2(2 * y[:, 4:10] - 1, 2 * y[:, 10:16] - 1))


def pc_seeds(D, pred, lab):
    """Per-case seed errors for 4 wavelengths and 6 phase differences (C0 = squares, C1-C3 = |e|; PM, DEG)."""
    lam, dphi = seed_targets(D, lab["seeds"])
    rng_nm = D.K["lam_max"] - D.K["lam_min"]
    el = pred["lam"] - lam; ep = V.wrap(pred["dphi"] - dphi)
    L = dict(C0=(el ** 2).mean(1), C1=np.abs(el).mean(1), PM=((el * rng_nm * 1000) ** 2).mean(1))
    P = dict(C0=((ep / np.pi) ** 2).mean(1), C1=np.abs(ep / np.pi).mean(1), DEG=(np.degrees(ep) ** 2).mean(1),
             C1adj=np.abs(ep[:, ADJ] / np.pi).mean(1), P2=((ep / (2 * np.pi)) ** 2).mean(1))
    for d in (L, P):
        d["C2"] = d["C1"]; d["C3"] = d["C1"]
    return L, P


def summ(pc):
    return {k: float(np.sqrt(v.mean())) if k in V.RMS_KEYS else float(v.mean()) for k, v in pc.items()}


def score(D, task, y, lab):
    kin, kout = SPEC[task]; p = decode(D, kout, y)
    if kout == "spec":
        return dict(spec=V.pc_spec(D, p, lab["spec"]))
    if kout == "map":
        return dict(map=V.pc_map(D, p, lab["map"]))
    L, P = pc_seeds(D, p, lab)
    return dict(lam=L, phi=P)


def _gpu_tensor(D, kind, idx, dev):
    """Encoded inputs/targets straight to the GPU in blocks (no 1.5 GB host copy for maps)."""
    import torch
    if kind != "map":
        return torch.as_tensor(np.ascontiguousarray(encode(D, kind, D.labels(idx, maps=False)), dtype=np.float32), device=dev)
    T = torch.empty((len(idx), 6724), dtype=torch.float32, device=dev)
    for a in range(0, len(idx), 4000):
        T[a:a + 4000] = torch.as_tensor(D.labels(idx[a:a + 4000])["map"].reshape(-1, 6724), device=dev)
    return T


def train(task, seeds, max_epochs=400, stop_at=None, min_minutes=0.0):
    """stop_at: 'YYYY-MM-DDTHH:MM' local time. Training stops there (best state so far kept, flagged 'truncated');
    a network is not started if fewer than min_minutes remain."""
    import torch, datetime
    import v13_rebuild as RB
    from v5_common import DEV
    t_stop = datetime.datetime.fromisoformat(stop_at).timestamp() if stop_at else None
    if t_stop and time.time() > t_stop - 60 * min_minutes:
        print(f"[S5 {task}] skipped: less than {min_minutes} min before {stop_at}", flush=True); return
    D = D4(); kin, kout = SPEC[task]; t0 = time.time()
    X = {k: _gpu_tensor(D, kin, D.idx[k], DEV) for k in ("fit", "es")}
    Y = {k: _gpu_tensor(D, kout, D.idx[k], DEV) for k in ("fit", "es")}
    print(f"[S5 {task}] data on GPU: fit {X['fit'].shape[0]}, es {X['es'].shape[0]} in {(time.time() - t0) / 60:.1f} min", flush=True)
    lab_es = D.labels(D.idx["es"], maps=(kout == "map"))
    for s in seeds:
        nm = f"S5_{task}_s{s}"
        if os.path.exists(os.path.join(S5, nm + ".json")):
            print(nm, "done"); continue
        if t_stop and time.time() > t_stop - 60 * min_minutes:
            print(f"[{nm}] skipped: less than {min_minutes} min before {stop_at}", flush=True); break
        truncated = False
        torch.manual_seed(s); t1 = time.time()
        m = RB.net(X["fit"].shape[1], Y["fit"].shape[1], WIDTH[task]).to(DEV)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
        g = torch.Generator(device=DEV).manual_seed(100 + s)
        best, best_ep, best_state, n = 1e9, 0, None, X["fit"].shape[0]
        for ep in range(max_epochs):
            m.train(); perm = torch.randperm(n, generator=g, device=DEV)
            for b in range(0, n, 256):
                j = perm[b:b + 256]
                loss = ((m(X["fit"][j]) - Y["fit"][j]) ** 2).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                v = float(sum(((m(X["es"][a:a + 1024]) - Y["es"][a:a + 1024]) ** 2).sum() for a in range(0, X["es"].shape[0], 1024)) / Y["es"].numel())
            sch.step(v)
            if v < best:
                best, best_ep = v, ep; best_state = {k: t.clone() for k, t in m.state_dict().items()}
            if ep - best_ep >= 25:
                break
            if t_stop and time.time() > t_stop:
                truncated = True; print(f"[{nm}] stopped at {stop_at} after epoch {ep}", flush=True); break
        m.load_state_dict(best_state); m.eval()
        y_es = RB.predict(m, X["es"].cpu().numpy())
        met = {k: summ(v) for k, v in score(D, task, y_es, lab_es).items()}
        torch.save(dict(state=best_state, d_in=X["fit"].shape[1], d_out=Y["fit"].shape[1], H=WIDTH[task], task=task, seed=s), os.path.join(S5, nm + ".pt"))
        V.jdump(dict(name=nm, task=task, seed=s, H=WIDTH[task], n_fit=int(n), best_epoch=best_ep, epochs=ep + 1, es_mse=best, truncated=truncated,
                     minutes=(time.time() - t1) / 60, es_metrics=met), os.path.join(S5, nm + ".json"))
        print(f"[{nm}] best epoch {best_ep} of {ep + 1}, es mse {best:.3e}, {(time.time() - t1) / 60:.1f} min | es {met}", flush=True)
        del m, opt; torch.cuda.empty_cache()


def _boot(pc, n_boot=1000, seed=0):
    n = len(next(iter(pc.values()))); rs = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    return {k: [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]
            for k, v in pc.items() for st in [np.sqrt(v[rs].mean(1)) if k in V.RMS_KEYS else v[rs].mean(1)]}


def final():
    """Score every trained S5 network (single seeds + seed ensemble) on P3k4, once."""
    import torch
    import v13_rebuild as RB
    from v5_common import DEV
    out_p = os.path.join(S5, "s5_final.json")
    if os.path.exists(out_p) and os.environ.get("MI_FINAL_DRYRUN") != "1":
        print("S5 final already done"); return
    dry = os.environ.get("MI_FINAL_DRYRUN") == "1"
    if not dry:
        os.environ["MI_TEST_UNLOCK"] = "1"
    D = D4(); part = D.idx["es"][:500] if dry else D.idx["P3k4"]
    lab = D.labels(part, maps=True)
    res = dict(part="es[:500] (dry run)" if dry else "P3k4", n=int(len(part)), paper_4seed=PAPER4, K=D.K, models={})
    for task, (kin, kout) in SPEC.items():
        nms = sorted(f[:-5] for f in os.listdir(S5) if f.startswith(f"S5_{task}_s") and f.endswith(".json")
                     and not json.load(open(os.path.join(S5, f), encoding="utf-8")).get("truncated"))   # time-truncated networks are not scored
        if not nms:
            continue
        X = np.ascontiguousarray(encode(D, kin, lab), dtype=np.float32); ys = []
        for nm in nms:
            ck = torch.load(os.path.join(S5, nm + ".pt"), map_location=DEV, weights_only=False)
            m = RB.net(ck["d_in"], ck["d_out"], ck["H"]).to(DEV); m.load_state_dict(ck["state"]); m.eval()
            ys.append(RB.predict(m, X)); del m; torch.cuda.empty_cache()
        for tag, y in [(nm, y) for nm, y in zip(nms, ys)] + ([(f"S5_{task}_ens{len(ys)}", np.mean(ys, 0))] if len(ys) > 1 else []):
            for what, pc in score(D, task, y, lab).items():
                tt = dict(spec=task, map=task, lam="T5", phi="T6")[what]
                key = f"{tt}|{tag}"
                res["models"][key] = dict(summary=summ(pc), ci95=_boot(pc), single_seed=not tag.endswith(tuple(f"ens{k}" for k in range(2, 10))))
                np.savez(os.path.join(S5, f"pc_{tt}_{tag}{'_dry' if dry else ''}.npz"), **pc)
    # calibration on the 4-seed experiment: single-seed mean per convention vs the paper's 4-seed number
    cal = {}
    for c in ("C0", "C1", "C2", "C3"):
        errs = {}
        for tt, pv in PAPER4.items():
            vals = [r["summary"][c] for k, r in res["models"].items() if k.startswith(tt + "|") and r["single_seed"] and c in r["summary"]]
            if vals:
                errs[tt] = dict(ours_pct=100 * float(np.mean(vals)), paper_pct=pv, log_ratio=float(np.log(100 * np.mean(vals) / pv)))
        cal[c] = dict(per_task=errs, mean_abs_log=float(np.mean([abs(e["log_ratio"]) for e in errs.values()])) if errs else None)
    res["calibration"] = cal
    V.jdump(res, out_p if not dry else os.path.join(S5, "s5_final_dry.json"))
    print(json.dumps({c: v["mean_abs_log"] for c, v in cal.items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("inspect", "prep", "train", "final"))
    ap.add_argument("--task", choices=list(SPEC)); ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--max-epochs", type=int, default=400)
    ap.add_argument("--stop-at"); ap.add_argument("--min-minutes", type=float, default=0.0)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.task, a.seeds, a.max_epochs, a.stop_at, a.min_minutes)
    else:
        globals()[a.cmd]()
