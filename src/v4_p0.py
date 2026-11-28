"""v4 P0: regime diagnostics + extrapolation split file + metric backfill (no training, val only).

    python src/v4_p0.py
Writes results_v4/p0_regime.json, backfill_val.json, extrap_split.npz/json, regime_diag.png.
"""
import os, sys, json, math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C
from v4_common import V2, V3, V4, DEV
from data import Dataset

DATA_NOISE = 0.016          # per-pixel data noise std (map units), from v2/v3
H_J_S = 6.62607015e-34; C_M_S = 299792458.0
PAPER = dict(white_photons_per_bin=10.0, ase_photons_per_bin=100.0, seed_db_expt=-25.0, seed_db_sim=-50.0,
             ase_band_expt_nm=(1544.5, 1557.5), ase_band_sim_nm=(1559.4, 1564.6), sim_peak_W=1.77)


def circ(d):
    return np.abs((d + np.pi) % (2 * np.pi) - np.pi)


def offstd(maps, msk):
    """mean over off-diagonal pixels of the per-pixel std across cases."""
    return float(maps[:, msk].std(0, ddof=1).mean())


def offvar(maps, msk):
    return float(maps[:, msk].var(0, ddof=1).mean())


def main():
    ds = Dataset()
    out = {}
    msk = C.offdiag_mask()
    va = ds.splits["val"]
    ref = C.ref_rmse(ds, "val")
    out["ref_val"] = ref

    # ---------------- 4. extrapolation split (file only) ----------------
    lo, hi = 1551.3, 1556.3
    thr = hi - 0.15 * (hi - lo)
    lmax = ds.raw["seeds"][:, :2].max(1)
    held = np.nonzero(lmax > thr)[0]
    inr = np.nonzero(lmax <= thr)[0]
    tr, vv, te = ds.raw["train"], ds.raw["val"], ds.raw["test"]
    np.savez(os.path.join(V4, "extrap_split.npz"), held_out=held, in_range=inr, threshold_nm=thr,
             in_range_train_pool=np.setdiff1d(inr, np.concatenate([vv, te])))
    sp = dict(threshold_nm=thr, rule="held out if max(lambda1, lambda2) > threshold (either seed in the top 15% of 1551.3-1556.3 nm)",
              n_total=int(len(lmax)), n_held_out=int(len(held)), frac_held_out=float(len(held) / len(lmax)),
              n_in_range=int(len(inr)),
              overlap_with_standard_split=dict(train=int(np.isin(tr, held).sum()), val=int(np.isin(vv, held).sum()),
                                               test=int(np.isin(te, held).sum())),
              note="split file only; nothing in v4 trains or evaluates on it")
    C.jdump(sp, os.path.join(V4, "extrap_split.json"))
    out["extrap_split"] = sp
    print("extrap split", sp, flush=True)

    # ---------------- backfill v2/v3 metrics from saved val predictions ----------------
    lyap = json.load(open(os.path.join(V2, "lyapunov.json"))) if os.path.exists(os.path.join(V2, "lyapunov.json")) else {}
    back = {}
    for root, tag in ((V2, "v2"), (V3, "v3")):
        for name in sorted(os.listdir(root)):
            pp = os.path.join(root, name, "predictions.npz")
            if not os.path.exists(pp):
                continue
            z = np.load(pp)
            if "val_spec" not in z or "val_map" not in z:
                continue
            r = C.all_metrics(z["val_spec"], z["val_map"], va["spec"], va["map"], ref)
            gp = os.path.join(root, name, "gradnorms.npy")
            if os.path.exists(gp):
                g = np.load(gp)
                if g.ndim == 2 and g.shape[0]:
                    r["grad"] = C.grad_stats(g[:, 1])
            fj = os.path.join(root, name, "final.json")
            if os.path.exists(fj):
                f = json.load(open(fj))
                if "chaos_log_growth" in f:
                    r["chaos"] = f["chaos_log_growth"]
                r["train_n"] = f.get("train_n", f.get("n_train", f.get("train_cases")))
            if name in lyap:
                r["chaos"] = lyap[name]["log_growth_final"]
            back[f"{tag}/{name}"] = r
    C.jdump(back, os.path.join(V4, "backfill_val.json"))
    print("backfilled", len(back), "models", flush=True)

    # ---------------- 1. case-to-case variation ----------------
    data_var = offvar(va["map"], msk)
    cc = dict(data=dict(map_std=offstd(va["map"], msk), map_std_noise_corr=math.sqrt(max(data_var - DATA_NOISE ** 2, 0)),
                        spec_std=float(va["spec"].std(0, ddof=1).mean()),
                        spec_std_per_px=va["spec"].std(0, ddof=1).tolist(),
                        map_std_px=va["map"].std(0, ddof=1).tolist()))
    vt = ds.torch_split("val", DEV)
    preds = {}
    for s in range(3):
        z = np.load(os.path.join(V2, f"ABC_s{s}", "predictions.npz"))
        preds[f"ABC_s{s}"] = (z["val_spec"], z["val_map"])
    preds["SIGMA_v3"] = tuple(np.load(os.path.join(V3, "SIGMA", "predictions.npz"))[k] for k in ("val_spec", "val_map"))
    for s in range(3):
        z = np.load(os.path.join(V2, f"mlp_s{s}", "predictions.npz"))
        preds[f"MLP_s{s}"] = (z["val_spec"], z["val_map"])
    z = np.load(os.path.join(V2, "mlp_n3000_s0", "predictions.npz"))
    preds["MLP_n2989_s0"] = (z["val_spec"], z["val_map"])
    # Monte Carlo noise of the 1024-shot ABC predictions: second independent draw
    m0, _ = C.load_abc("ABC_s0", ds)
    s_a, m_a = C.mc_predict(m0, vt["seeds"], vt["idx"], 1024, seed=2024)
    s_b, m_b = C.mc_predict(m0, vt["seeds"], vt["idx"], 1024, seed=777)
    mc_var = float(((m_a - m_b)[:, msk] ** 2).mean() / 2)
    cc["abc_mc_noise_std_1024"] = math.sqrt(mc_var)
    for k, (ps, pm) in preds.items():
        v = offvar(pm, msk)
        corr = mc_var if k.startswith("ABC") else 0.0
        cc[k] = dict(map_std=offstd(pm, msk), map_std_noise_corr=math.sqrt(max(v - corr, 0)),
                     spec_std=float(ps.std(0, ddof=1).mean()), spec_std_per_px=ps.std(0, ddof=1).tolist(),
                     map_std_px=pm.std(0, ddof=1).tolist())
        cc[k]["ratio_to_data_noise_corr"] = cc[k]["map_std_noise_corr"] / cc["data"]["map_std_noise_corr"]
        cc[k]["spec_ratio_to_data"] = cc[k]["spec_std"] / cc["data"]["spec_std"]
        print(f"case-to-case {k}: map std {cc[k]['map_std_noise_corr']:.4f} (ratio {cc[k]['ratio_to_data_noise_corr']:.2f}) "
              f"spec std {cc[k]['spec_std']:.4f} (ratio {cc[k]['spec_ratio_to_data']:.2f})", flush=True)
    out["case_to_case"] = {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_px")} if isinstance(v, dict) else v
                           for k, v in cc.items()}
    np.savez(os.path.join(V4, "p0_case_std.npz"), **{f"{k}_map": np.asarray(v["map_std_px"]) for k, v in cc.items() if isinstance(v, dict)},
             **{f"{k}_spec": np.asarray(v["spec_std_per_px"]) for k, v in cc.items() if isinstance(v, dict)})

    # ---------------- 2. seed sensitivity ----------------
    pool = C.full_pool(ds)
    ps_, pr = pool["seeds"], pool["r"]
    sens = dict(cases=[], model_sweep={}, neighbours={})
    ncase = 10
    sweep_models = {f"ABC_s{s}": C.load_abc(f"ABC_s{s}", ds)[0] for s in range(3)}
    msig, smsig, _ = C.load_v3("SIGMA", ds)
    dphi = 2 * np.pi * np.arange(8) / 8
    for name in list(sweep_models) + ["SIGMA_v3"]:
        rows = []
        for c in range(ncase):
            sd = vt["seeds"][c:c + 1].repeat(8, 1).clone()
            sd[:, 3] = sd[:, 3] + torch.tensor(dphi, dtype=sd.dtype, device=DEV)
            ix = vt["idx"][c:c + 1].repeat(8)
            if name == "SIGMA_v3":
                _, mp = C.det_predict(smsig, sd, ix, B=8)
            else:
                _, mp = C.mc_predict(sweep_models[name], sd, ix, 1024, seed=2024, B=8)   # common random numbers
            d = [float(np.sqrt(((mp[j] - mp[0])[msk] ** 2).mean())) for j in range(8)]
            rows.append(dict(std=float(mp[:, msk].std(0, ddof=1).mean()), rms_diff_vs_dphi=d))
        sens["model_sweep"][name] = dict(mean_std=float(np.mean([r["std"] for r in rows])),
                                         rms_diff_vs_dphi=np.mean([r["rms_diff_vs_dphi"] for r in rows], 0).tolist(),
                                         dphi=dphi.tolist())
        print(f"sweep {name}: std over phi2 {sens['model_sweep'][name]['mean_std']:.4f}; rms diff vs dphi "
              f"{np.round(sens['model_sweep'][name]['rms_diff_vs_dphi'], 4).tolist()}", flush=True)
    # measured neighbours: |dlam| < 0.1 nm for both seeds (either order), |dphi1| < 0.5 rad
    tol, ptol = 0.1, 0.5
    bins = np.array([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi + 1e-9])
    nb_data, nb_model, nb_sigma = [], [], []
    m0 = sweep_models["ABC_s0"]
    for c in range(ncase):
        l1, l2, p1, p2 = [float(x) for x in va["seeds"][c]]
        dmatch = (np.abs(ps_[:, 0] - l1) < tol) & (np.abs(ps_[:, 1] - l2) < tol) & (circ(ps_[:, 2] - p1) < ptol)
        smatch = (np.abs(ps_[:, 1] - l1) < tol) & (np.abs(ps_[:, 0] - l2) < tol) & (circ(ps_[:, 3] - p1) < ptol)
        sel = np.nonzero(dmatch | smatch)[0][:40]
        if len(sel) < 3:
            continue
        dph2 = np.where(dmatch[sel], circ(ps_[sel, 3] - p2), circ(ps_[sel, 2] - p2))
        dlam = np.where(dmatch[sel], np.abs(ps_[sel, 0] - l1) + np.abs(ps_[sel, 1] - l2),
                        np.abs(ps_[sel, 1] - l1) + np.abs(ps_[sel, 0] - l2))
        dmaps = (np.asarray(pr[np.sort(sel)])[np.argsort(np.argsort(sel))] + 1) / 2
        own = va["map"][c]
        dd = np.sqrt(((dmaps - own[None])[:, msk] ** 2).mean(1))
        # model on the same inputs (val case + neighbours), common random numbers
        sd = torch.tensor(np.concatenate([va["seeds"][c:c + 1], ps_[sel]]), dtype=torch.float32, device=DEV)
        ix = torch.tensor(np.concatenate([va["idx"][c:c + 1], pool["idx"][sel]]), dtype=torch.float32, device=DEV)
        _, mm = C.mc_predict(m0, sd, ix, 1024, seed=2024, B=8)
        dm = np.sqrt(((mm[1:] - mm[0][None])[:, msk] ** 2).mean(1))
        _, ms = C.det_predict(smsig, sd, ix, B=8)
        dsg = np.sqrt(((ms[1:] - ms[0][None])[:, msk] ** 2).mean(1))
        sens["cases"].append(dict(val_pos=c, n_nb=int(len(sel)), dphi2=dph2.tolist(), dlam=dlam.tolist(),
                                  data_rms=dd.tolist(), abc_rms=dm.tolist(), sigma_rms=dsg.tolist()))
        nb_data += list(zip(dph2, dd)); nb_model += list(zip(dph2, dm)); nb_sigma += list(zip(dph2, dsg))
    def binned(pairs):
        a = np.asarray(pairs)
        if len(a) == 0:
            return []
        return [dict(lo=float(bins[i]), hi=float(bins[i + 1]), n=int(((a[:, 0] >= bins[i]) & (a[:, 0] < bins[i + 1])).sum()),
                     mean=float(a[(a[:, 0] >= bins[i]) & (a[:, 0] < bins[i + 1]), 1].mean()) if ((a[:, 0] >= bins[i]) & (a[:, 0] < bins[i + 1])).any() else None)
                for i in range(len(bins) - 1)]
    sens["neighbours"] = dict(tol_nm=tol, phi1_tol=ptol, data=binned(nb_data), abc_s0=binned(nb_model), sigma_v3=binned(nb_sigma),
                              data_pair_noise_floor=math.sqrt(2) * DATA_NOISE,
                              abc_pair_mc_floor=math.sqrt(2) * cc["abc_mc_noise_std_1024"])
    print("neighbour map change by |dphi2| bin: data", [b["mean"] for b in sens["neighbours"]["data"]],
          "ABC", [b["mean"] for b in sens["neighbours"]["abc_s0"]], "SIGMA", [b["mean"] for b in sens["neighbours"]["sigma_v3"]], flush=True)
    out["seed_sensitivity"] = sens

    # ---------------- 3. calibrated noise budget ----------------
    budget = {}
    for name, mm_ in list(sweep_models.items()) + [("SIGMA_v3", msig)]:
        budget[name] = noise_budget(mm_)
    out["noise_budget"] = budget
    out["paper"] = PAPER
    nb0 = budget["ABC_s0"]
    print("noise budget ABC_s0:", {k: v for k, v in nb0.items() if not isinstance(v, list)}, flush=True)
    C.jdump(out, os.path.join(V4, "p0_regime.json"))
    plot(out, cc, nb0)
    print("P0 done", flush=True)


@torch.no_grad()
def noise_budget(m):
    cfg = m.cfg
    gP0 = float(m.gP0()); P0 = gP0 / cfg.gamma                             # W
    dt = m.dt
    lam = m.lam.double().cpu().numpy()
    S = m.noise_psd().double().cpu().numpy()                               # per-bin power, ortho units
    E_bin = S * P0 * dt * 1e-12                                            # J per 10 GHz bin
    hnu = H_J_S * C_M_S / (lam * 1e-9)
    photons = E_bin / hnu
    pump = np.exp(-2 * math.log(2) * m.t.double().cpu().numpy() ** 2 / cfg.pump_fwhm ** 2)
    E_pump = (pump ** 2).sum() * P0 * dt * 1e-12
    env = np.exp(-2 * math.log(2) * m.t.double().cpu().numpy() ** 2 / cfg.seed_fwhm ** 2)
    seed_lams = np.linspace(1551.3, 1556.3, 11)
    lev = m.seed_level(torch.tensor(seed_lams, dtype=m.rdtype, device=m.t.device)).double().cpu().numpy()
    E_seed = lev * (env ** 2).sum() * P0 * dt * 1e-12                      # J per seed
    band = np.abs(lam - cfg.lam0) <= cfg.band_nm
    ase = (lam >= PAPER["ase_band_expt_nm"][0]) & (lam <= PAPER["ase_band_expt_nm"][1])
    E_noise_band = E_bin[band].sum()
    # per-bin seed energy at its own frequency vs noise in that bin
    Sf = np.abs(np.fft.fft(env, norm="ortho")) ** 2
    seed_peak_bin_frac = Sf.max() / Sf.sum()
    seed_bins = [int(np.argmin(np.abs(lam - l))) for l in seed_lams]
    snr_bin = [10 * np.log10(lev[i] * (env ** 2).sum() * seed_peak_bin_frac / S[b]) for i, b in enumerate(seed_bins)]
    def db(x):
        return float(10 * np.log10(x))
    return dict(gP0_per_km=gP0, P0_W=P0, pump_energy_pJ=E_pump * 1e12, pump_photons=E_pump / hnu[0],
                noise_db_param=float(m.noise_db), pump_jitter_rel=float(m.pjit()),
                seed_db_param=float(m.seed_db), seed_level_db_over_range=[db(x) for x in lev], seed_lams=seed_lams.tolist(),
                seed_energy_pJ=(E_seed * 1e12).tolist(),
                noise_photons_per_bin_ase_band_mean_db=db(photons[ase].mean()),
                noise_photons_per_bin_outside_ase_mean_db=db(photons[~ase].mean()),
                noise_photons_per_bin_mi_band_mean_db=db(photons[band].mean()),
                noise_photons_per_bin_max_db=db(photons.max()), lam_at_noise_max=float(lam[np.argmax(photons)]),
                noise_energy_mi_band_pJ=E_noise_band * 1e12,
                seed_to_noise_mi_band_db_per_seed=[db(e / E_noise_band) for e in E_seed],
                seed_to_noise_same_bin_db=snr_bin,
                noise_to_pump_db=db(E_bin.sum() / E_pump), bin_width_GHz=1e3 / cfg.T,
                lam=lam.tolist(), photons_per_bin=photons.tolist())


def plot(out, cc, nb0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    keys = ["data", "ABC_s0", "ABC_s1", "ABC_s2", "SIGMA_v3", "MLP_s0", "MLP_n2989_s0"]
    vals = [cc[k]["map_std_noise_corr"] for k in keys]
    a.bar(range(len(keys)), vals, color=["#333"] + ["#3a6ea5"] * 4 + ["#c76b29"] * 2)
    a.set_xticks(range(len(keys))); a.set_xticklabels(keys, rotation=30, fontsize=8)
    a.set_ylabel("off-diagonal per-pixel std across val cases\n(noise-corrected)")
    a.set_title("Case-to-case map variation (val, 100 cases)")
    a = ax[0, 1]
    wl = np.arange(82)
    for k, c in (("data", "#333"), ("ABC_s0", "#3a6ea5"), ("MLP_s0", "#c76b29")):
        a.plot(cc[k]["spec_std_per_px"], color=c, label=k, lw=1.5)
    a.set_xlabel("detector pixel"); a.set_ylabel("std across val cases"); a.legend(); a.set_title("Case-to-case spectrum variation")
    a = ax[1, 0]
    nbs = out["seed_sensitivity"]["neighbours"]
    xs = [0.5 * (b["lo"] + b["hi"]) for b in nbs["data"]]
    for k, c, lab in (("data", "#333", "data: measured neighbours"), ("abc_s0", "#3a6ea5", "ABC s0 on the same inputs"),
                      ("sigma_v3", "#7a9a3a", "v3 sigma on the same inputs")):
        a.plot(xs, [b["mean"] for b in nbs[k]], "o-", color=c, label=lab)
    sw = out["seed_sensitivity"]["model_sweep"]["ABC_s0"]
    dph = np.asarray(sw["dphi"]); dph = np.minimum(dph, 2 * np.pi - dph)
    a.plot(dph, sw["rms_diff_vs_dphi"], "x", color="#3a6ea5", label="ABC s0: pure phi2 sweep")
    a.axhline(nbs["data_pair_noise_floor"], color="#333", ls=":", lw=1, label="data pair noise floor")
    a.axhline(nbs["abc_pair_mc_floor"], color="#3a6ea5", ls=":", lw=1, label="ABC 1024-shot pair floor")
    a.set_xlabel("|delta phi2| (rad)"); a.set_ylabel("off-diag RMS map difference"); a.legend(fontsize=7)
    a.set_title("Seed-phase sensitivity (10 val cases)")
    a = ax[1, 1]
    lam = np.asarray(nb0["lam"]); ph = np.asarray(nb0["photons_per_bin"]); o = np.argsort(lam)
    a.semilogy(lam[o], ph[o], color="#3a6ea5", label="ABC s0 calibrated input noise")
    a.axhline(PAPER["ase_photons_per_bin"], color="#c76b29", ls="--", label="paper sim ASE 100 photons/bin")
    a.axhline(PAPER["white_photons_per_bin"], color="#7a9a3a", ls="--", label="paper sim white 10 photons/bin")
    a.axvspan(*PAPER["ase_band_expt_nm"], color="#ddd", alpha=0.5, label="expt ASE filter band")
    a.axvline(1556.8, color="k", lw=0.8)
    a.set_xlim(1535, 1580); a.set_xlabel("wavelength (nm)"); a.set_ylabel("photons per 10 GHz bin"); a.legend(fontsize=7)
    a.set_title("Calibrated noise budget")
    fig.tight_layout(); fig.savefig(os.path.join(V4, "regime_diag.png"), dpi=120)


if __name__ == "__main__":
    main()
