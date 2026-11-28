"""v7 analysis: results_v7/metrics_v7.md + .json, seed_structure.png, latent_outliers.png,
example_maps_v7.png.  Reads val data only (test / band numbers come from results_v7/final/results_final.json).
"""
import os, sys, json, glob, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
from v7_common import V7, CK7, DEV
import v5_ref as R

LABEL = dict(BASE="BASE (v6 pooled, nominal inputs)", S1cond="BASE + S1 input condition", A="A control", W="W map loss x4", B="B difference loss",
             C="C variance matching", D="D diff + var, Fisher-z", N="N noise pinned -10 dB", C2="C2 variance matching x30", C2last="C2 last state (variance matched)", N2="N2 noise pinned -10 dB + diff loss", E="E line noise", F="F latents, seeds-only", F__diag="F latents, diagnostic", F2="F2 latents (stabilised), seeds-only", F2__diag="F2 latents (stabilised), diagnostic",
             v5_llt="LLᵀ (v5 reference)")
ORDER = ["BASE", "S1cond", "A", "W", "B", "C", "D", "C2", "C2last", "N", "N2", "E", "F", "F__diag", "F2", "F2__diag", "v5_llt"]
TARGET_STD, DATA_PHASE = 0.075, 0.072
INK, MUTED, BLUE, GREY, RED = "#1f2430", "#6b7280", "#3b6fb6", "#9aa3af", "#b4472f"
UNITS = [("pump power", "%", 100.0), ("seed power", "dB", 1.0), ("broadband noise", "dB", 1.0), ("seed-pump phase", "rad", 1.0)]


def lab(arm):
    base, _, s = arm.partition("_s") if arm not in LABEL else (arm, "", "")
    return LABEL.get(arm, LABEL.get(base, base) + (f" (seed {s})" if s else ""))


def load_runs():
    runs = {}
    for f in sorted(glob.glob(os.path.join(V7, "runs", "*", "final.json"))):
        name = os.path.basename(os.path.dirname(f))
        if not name.startswith("smoke"):
            runs[name] = json.load(open(f, encoding="utf-8"))
    return runs


def llt_models(D):
    out = []
    tr = D.torch("train")
    for s in range(3):
        ck = torch.load(os.path.join(C.CK5, f"ref_llt_s{s}.pt"), map_location=DEV, weights_only=False)
        net = R.build(False, tr); net.load_state_dict(ck["state"]); net.eval()
        mu, sd = ck["mu"].to(DEV), ck["sd"].to(DEV)

        def pf(seeds, idx, shots, ns, net=net, mu=mu, sd=sd):
            with torch.no_grad():
                ps, pm = net(R.make_x(seeds, idx, mu, sd))
            return ps.cpu().numpy(), pm.cpu().numpy()
        out.append(pf)
    return out


def fmt(x, n=4, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def val_row(name, m, learned=None):
    r = [name, fmt(m["spec_rmse"]), fmt(m["map_rmse"]), fmt(m["spec_vrmse"], 3), fmt(m["map_vrmse"], 3), fmt(m["spec_skill"], 3, True), fmt(m["map_skill"], 4, True),
         fmt(m["map_valid_frac"], 2), fmt(m.get("case_std")), fmt(m.get("phase_sens")), fmt(m.get("flip_ratio"), 2), fmt(m.get("flip_shift"), 2, True)]
    return "| " + " | ".join(r) + " |"


VAL_HEAD = ("| model | spec RMSE | map RMSE | spec VRMSE | map VRMSE | spec skill | map skill | valid | case-to-case std | phase sens. | flip amp. ratio | flip shift (rad) |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|")


def main():
    D = C.V5Data()
    va = D.torch("val_nb")
    mean = D.train_mean("train")
    vmap = va["map"].cpu().numpy(); vspec = va["spec"].cpu().numpy()
    runs = load_runs()
    cond = json.load(open(C7.COND_FILE, encoding="utf-8")) if os.path.exists(C7.COND_FILE) else None
    flip = json.load(open(os.path.join(V7, "s1_flip.json"), encoding="utf-8"))
    scan = json.load(open(os.path.join(V7, "s1_scan.json"), encoding="utf-8"))
    win = json.load(open(os.path.join(V7, "s2_winner.json"), encoding="utf-8")) if os.path.exists(os.path.join(V7, "s2_winner.json")) else None
    fpath = os.path.join(V7, "final", "results_final.json")
    final = json.load(open(fpath, encoding="utf-8")) if os.path.exists(fpath) else None
    groups = C7.build_groups(D, n_groups=6, n_max=24, n_min=24)

    # ---- val metrics of every model (BASE from the S1 confirmation, LL^T computed here)
    val = {}
    if cond:
        val["BASE"] = cond["nominal_confirm"]
        if cond.get("adopted"):
            val["S1cond"] = cond["best_confirm"]
    for name, fin in runs.items():
        val[name] = fin["val_nb"]
        if "val_nb_diagnostic" in fin:
            val[name.replace("_s", "__diag_s")] = fin["val_nb_diagnostic"]
    llt_pred = None
    try:
        mets = []
        for s, pf in enumerate(llt_models(D)):
            m, (ps, pm) = C7.structure_metrics(pf, va, groups, mean, shots=1, n_g=len(groups), n_m=24)
            mets.append(m)
            if s == 0:
                llt_pred = pm
        val["v5_llt"] = {k: float(np.mean([m[k] for m in mets])) for k in mets[0] if isinstance(mets[0][k], (int, float))}
    except Exception as e:
        print("LLT val metrics failed:", repr(e))
    data_struct = dict(case_std_raw=C7.case_std(vmap), case_std_fair_target=TARGET_STD, phase_sens_data=DATA_PHASE, flip=flip["summary"])

    def order_key(n):
        arm = n.rsplit("_s", 1)[0] if n not in ("BASE", "S1cond", "v5_llt") else n
        return (ORDER.index(arm) if arm in ORDER else 99, n)
    names = sorted(val, key=order_key)

    def nice(n):
        if n in LABEL:
            return LABEL[n]
        arm, _, s = n.rpartition("_s")
        return LABEL.get(arm, arm) + ("" if s == "0" else f" (seed {s})")

    # ---- seed_structure.png
    names_all = names; names = [n for n in names if val[n].get("phase_sens") is not None]      # diagnostic-mode rows have no phase sweep
    fig, axs = plt.subplots(1, 2, figsize=(11, 0.42 * len(names) + 1.8), sharey=True)
    for ax, key, tgt, tl, ttl in ((axs[0], "case_std", TARGET_STD, "fair data target 0.075", "Case-to-case variation of maps (off-diagonal std across val cases)"),
                                  (axs[1], "phase_sens", DATA_PHASE, "data 0.072", "Phase sensitivity (RMS map change, phase of seed 2 shifted by pi)")):
        v = [val[n].get(key) or 0.0 for n in names]
        y = np.arange(len(names))[::-1]
        ax.barh(y, v, height=0.62, color=[GREY if n == "v5_llt" else BLUE for n in names])
        for yi, vi in zip(y, v):
            ax.text(vi + 0.0012, yi, f"{vi:.3f}", va="center", fontsize=8, color=INK)
        ax.axvline(tgt, color=RED, lw=1.2, ls="--"); ax.set_ylim(-0.6, len(names) - 0.05)
        ax.text(tgt - 0.0008, len(names) - 0.12, tl, color=RED, fontsize=8, ha="right", va="top")
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, max(max(v), tgt) * 1.18); ax.set_yticks(y); ax.set_yticklabels([nice(n) for n in names], fontsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(labelsize=8, colors=MUTED); ax.grid(axis="x", color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
    fig.suptitle("Seed-specific map structure on the 70 non-band val cases (1,024 shots): every model vs the data", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(V7, "seed_structure.png"), dpi=150); plt.close(fig)
    names = names_all

    # ---- latent outliers
    lat_rows, lat_name = [], next((n for n in ("F2_s0", "F_s0") if n in runs), None)
    if lat_name:
        L = runs[lat_name]["latent"]
        z = np.asarray(L["z_std"]); sd = np.asarray(L["prior_sd"]); seeds = np.asarray(L["seeds"])
        top = np.argsort(-np.sqrt((z ** 2).sum(1)))[:10]
        fig, axs = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
        y = np.arange(len(top))[::-1]
        for k, (nm, unit, sc) in enumerate(UNITS):
            ph = z[top, k] * sd[k] * sc
            axs[k].barh(y, ph, height=0.62, color=BLUE); axs[k].axvline(0, color=INK, lw=0.8)
            lim = max(np.abs(ph).max() * 1.35, 1e-6); axs[k].set_xlim(-lim, lim)
            for yi, vi in zip(y, ph):
                axs[k].text(vi + (0.04 * lim if vi >= 0 else -0.04 * lim), yi, f"{vi:+.2f}", va="center", ha="left" if vi >= 0 else "right", fontsize=8, color=INK)
            axs[k].set_title(f"{nm} offset ({unit}); prior sd {sd[k] * sc:.2f}", fontsize=9, color=INK, loc="left")
            for s_ in ("top", "right"):
                axs[k].spines[s_].set_visible(False)
            axs[k].tick_params(labelsize=8, colors=MUTED)
        axs[0].set_yticks(y); axs[0].set_yticklabels([f"{seeds[i, 0]:.2f} / {seeds[i, 1]:.2f} nm" for i in top], fontsize=8)
        fig.suptitle("The 10 val cases with the largest inferred case-level offsets (encoder reads the measured mean spectrum); labels = seed wavelengths", fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(V7, "latent_outliers.png"), dpi=150); plt.close(fig)
        for i in top:
            ph = z[i] * sd
            lat_rows.append(dict(case_idx=int(L["idx"][i]), seeds_nm=[float(seeds[i, 0]), float(seeds[i, 1])], norm_sd=float(np.sqrt((z[i] ** 2).sum())),
                                 pump_power_pct=float(100 * ph[0]), seed_power_db=float(ph[1]), noise_db=float(ph[2]), phase_rad=float(ph[3]),
                                 map_rmse_seeds_only=float(L["map_rmse_seeds_only"][i]), map_rmse_diagnostic=float(L["map_rmse_diagnostic"][i])))
        lat_all = dict(mean_abs_sd=np.abs(z).mean(0).tolist(), rms_sd=np.sqrt((z ** 2).mean(0)).tolist())
    else:
        lat_all = None

    # ---- example maps (4 val cases): data, BASE, best S2, best S3, LL^T
    s2 = [n for n in runs if runs[n]["arm"] in ("A", "W", "B", "C", "D", "C2", "N", "N2")]
    s3 = [n for n in runs if runs[n]["arm"] in ("E", "F", "F2")]
    best2 = (win["run"] if win and win["run"] in runs else None) or (max(s2, key=lambda n: runs[n]["val_nb"]["map_skill"]) if s2 else None)
    best3 = max(s3, key=lambda n: runs[n]["val_nb"]["map_skill"]) if s3 else None
    cols = [("data", vmap)]
    try:
        base = C7.build_v7(D, cond=dict(C7.NOMINAL)); base.eval()
        _, bm = C7.predict(base, va["seeds"], va["idx"], 1024, 2024)
        cols.append(("BASE", bm)); del base
    except Exception as e:
        print("BASE val prediction failed:", repr(e)); bm = None
    for tag, n in (("best S2", best2), ("best S3", best3)):
        if n:
            cols.append((f"{tag}: {nice(n)}", np.load(os.path.join(V7, "runs", n, "predictions.npz"))["val_map"].astype(np.float64)))
    if llt_pred is not None:
        cols.append(("LLᵀ (seed 0)", llt_pred))
    ref = bm if bm is not None else cols[-1][1]
    err = np.sqrt(((ref - vmap) ** 2).mean((1, 2)))
    pick = np.argsort(err)[[int(q * (len(err) - 1)) for q in (0.12, 0.37, 0.62, 0.87)]]
    wl = np.asarray(D.ds.corr_wl, dtype=np.float64) + 0.8
    fig, axs = plt.subplots(4, len(cols), figsize=(2.55 * len(cols) + 0.6, 10.2), squeeze=False)
    sv = va["seeds"].cpu().numpy()
    for r_, i in enumerate(pick):
        for c_, (ttl, M) in enumerate(cols):
            ax = axs[r_, c_]
            im = ax.imshow(2 * M[i] - 1, cmap="RdBu_r", vmin=-1, vmax=1, extent=[wl[0], wl[-1], wl[-1], wl[0]], interpolation="nearest")
            e = "" if c_ == 0 else f"\nmap RMSE {np.sqrt(((M[i] - vmap[i]) ** 2).mean()):.3f}"
            ax.set_title((ttl.replace(": ", ":" + chr(10)).replace(", seeds-only", "") if r_ == 0 else ttl.split(":")[0]) + e, fontsize=8, color=INK)
            ax.tick_params(labelsize=6, colors=MUTED)
            if c_ == 0:
                ax.set_ylabel(f"seeds {sv[i, 0]:.2f} / {sv[i, 1]:.2f} nm\nwavelength (nm)", fontsize=7, color=INK)
            else:
                ax.set_yticklabels([])
            if r_ < 3:
                ax.set_xticklabels([])
    cb = fig.colorbar(im, ax=axs, shrink=0.5, pad=0.015); cb.set_label("spectral correlation", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.suptitle("Correlation maps for 4 non-band val cases (rows span easy to hard for the BASE)", fontsize=10, color=INK, x=0.01, y=0.94, ha="left")
    fig.savefig(os.path.join(V7, "example_maps_v7.png"), dpi=140, bbox_inches="tight"); plt.close(fig)

    # ---- anomaly decomposition: size and pattern of (map - train-mean map) on off-diagonal pixels, pooled over val cases
    def decomp(pm):
        mu = np.asarray(mean["map"], dtype=np.float64)
        P = (np.asarray(pm, dtype=np.float64) - mu)[:, C7.OFF]; Dd = (vmap.astype(np.float64) - mu)[:, C7.OFF]
        a_ = math.sqrt((P ** 2).sum() / (Dd ** 2).sum()); c_ = float((P * Dd).sum() / math.sqrt((P ** 2).sum() * (Dd ** 2).sum()))
        return dict(amp_ratio=a_, pattern_corr=c_, offdiag_skill=2 * a_ * c_ - a_ * a_, best_skill_at_this_pattern=c_ * c_)
    dec = {}
    if bm is not None:
        dec["BASE"] = decomp(bm)
    try:
        lm = C7.build_v7(D, cond=dict(C7.NOMINAL), latent=True); lm.eval()
        for ndb in (-10.0, -20.0):
            z = torch.zeros(va["seeds"].shape[0], 4, device=DEV); z[:, 2] = ndb
            dec[f"BASE, input noise {ndb:+.0f} dB (S1b, no training)"] = decomp(C7.predict(lm, va["seeds"], va["idx"], 1024, 2024, z=z)[1])
        del lm
    except Exception as e:
        print("noise-offset decomposition failed:", repr(e))
    for n in sorted(runs, key=order_key):
        dec[nice(n)] = decomp(np.load(os.path.join(V7, "runs", n, "predictions.npz"))["val_map"])
        fd = os.path.join(V7, "runs", n, "predictions_diagnostic.npz")
        if os.path.exists(fd):
            dec[nice(n).replace("seeds-only", "diagnostic")] = decomp(np.load(fd)["val_map"])
    if llt_pred is not None:
        dec["LLᵀ (seed 0)"] = decomp(llt_pred)

    # ---- metrics_v7.md
    md = ["# v7 metrics", "", "RMSE in the paper's units (maps as (r + 1)/2). VRMSE of maps on |i - j| > 4. Skill = 1 - MSE / MSE(train-mean predictor).",
          "Val = the 70 non-band val cases, 1,024 shots. Seed-structure targets: case-to-case std 0.075 (fair target), phase sensitivity 0.072 (data).", ""]
    fs = flip["summary"]
    md += ["## S1.1 Phase-flip diagnostic (30 groups of training-pool cases, both seeds within 0.1 nm; BASE at 512 shots)", "",
           "| fit variable | data amplitude b | BASE amplitude b | ratio | phase shift c_model - c_data (rad) | consistency of the shift over groups (0-1) | data R2 | BASE R2 |", "|---|---|---|---|---|---|---|---|"]
    for k, nm in (("d", "phi2 - phi1"), ("s", "phi1 + phi2")):
        q = fs[k]
        md.append(f"| {nm} | {q['b_data']:.3f} | {q['b_model']:.3f} | {q['ratio']:.2f} | {q['shift']:+.2f} | {q['concentration']:.2f} | {q['r2_data']:.3f} | {q['r2_model']:.3f} |")
    md += ["", f"Distance from the idler-pair pixel to the pixel with the strongest phase dependence (median over groups): data {fs['data_peak_dist_px']:.1f} px, BASE {fs['model_peak_dist_px']:.1f} px.", ""]
    if cond:
        md += ["## S1.2 Input-condition scan (BASE frozen)", "", "Influence of each factor = range of val map skill over its settings (30 val cases, 512 shots):", "",
               "| factor | range of val map skill |", "|---|---|"]
        fn = dict(phi="seed-pump phase offset / sign", tau="timing delay", dur="seed duration", chirp="seed chirp", pump="pump wavelength offset", seedlam="common seed wavelength offset")
        md += [f"| {fn.get(k, k)} | {v:.4f} |" for k, v in sorted(cond["influence"].items(), key=lambda kv: -kv[1])]
        conf = sorted([v for v in scan.values() if v["tag"] == "confirm"], key=lambda v: -v["met"]["map_skill"])
        md += ["", "Confirmation on all 70 val cases at 1,024 shots (nominal + the top 5 of the screen):", "", "| setting (differences from nominal) | spec RMSE | map RMSE | map skill | case-to-case std | phase sens. | flip amp. ratio |", "|---|---|---|---|---|---|---|"]
        for v in conf:
            dif = {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v["cond"].items() if x != C7.NOMINAL[k]}
            m = v["met"]
            md.append(f"| {json.dumps(dif) if dif else 'nominal'} | {m['spec_rmse']:.4f} | {m['map_rmse']:.4f} | {m['map_skill']:+.4f} | {m['case_std']:.4f} | {m['phase_sens']:.4f} | {m['flip_ratio']:.2f} |")
        md += ["", f"**Decision:** best candidate gain in val map skill {cond['gain_val_map_skill']:+.4f} (threshold +0.01) -> {'adopted' if cond['adopted'] else 'nominal input conditions kept'}.", ""]
    md += ["## Val metrics of every model", "", VAL_HEAD] + [val_row(nice(n), val[n]) for n in names]
    md += ["", f"Data: raw case-to-case std of the val maps {data_struct['case_std_raw']:.4f} (includes measurement noise; fair target 0.075).", ""]
    if runs:
        md += ["## Learned calibration and training behaviour", "", "| run | best step | gamma*P0 | input noise (dB) | seed level (dB) | pump jitter | pool weights R1/R2/R3 | line amp pump/seed | line phase pump/seed (rad) | ASE / white (dB photons) | median grad norm | s/step |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in sorted(runs, key=order_key):
            f_ = runs[n]; l = f_["learned"]
            la = f"{l['line_amp_pump']:.3f} / {l['line_amp_seed']:.3f}" if "line_amp_pump" in l else "-"
            lp = f"{l['line_phase_pump']:.3f} / {l['line_phase_seed']:.3f}" if "line_phase_pump" in l else "-"
            nz = f"{l['noise_ase_db_photons']:.1f} / {l['noise_white_db_photons']:.1f}" if "noise_ase_db_photons" in l else "-"
            md.append(f"| {nice(n)} | {f_['best_step']} / {f_['steps']} | {l['gP0']:.2f} | {l['noise_db']:.1f} | {l['seed_db']:.1f} | {l['pjit']:.4f} | {' / '.join(f'{w:.2f}' for w in l['pool_w'])} | {la} | {lp} | {nz} | {f_['grad']['median']:.3g} | {f_['sec_per_step']:.2f} |")
        md.append("")
    if dec:
        md += ["## Why flat maps win: size and pattern of the seed-specific part", "",
               "Seed-specific part = map minus the train-mean map, off-diagonal pixels, pooled over the 70 val cases. Size = RMS of the model's part / RMS of the data's part. "
               "Pattern = correlation between the two. Off-diagonal skill = 2 x size x pattern - size^2; for a given pattern the best possible size equals the pattern correlation and the best skill is its square.", "",
               "| model | size (model / data) | pattern correlation | off-diagonal skill | best skill this pattern allows |", "|---|---|---|---|---|"]
        md += [f"| {k} | {v['amp_ratio']:.2f} | {v['pattern_corr']:+.3f} | {v['offdiag_skill']:+.3f} | {v['best_skill_at_this_pattern']:.3f} |" for k, v in dec.items()]
        md.append("")
    if win:
        md += [f"**S2 decision:** best candidate {win['best_candidate']} with gain over (A) {win['gain_over_A']:+.4f} in val map skill (threshold +0.005) -> carried forward: **{win['arm']}**.", ""]
    if lat_rows:
        md += [f"## Latent outliers ({lat_name}): the 10 val cases with the largest inferred offsets", "",
               "| case index | seeds (nm) | size (prior sd) | pump power | seed power | broadband noise | seed-pump phase | map RMSE seeds-only | map RMSE diagnostic |", "|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['case_idx']} | {r['seeds_nm'][0]:.2f} / {r['seeds_nm'][1]:.2f} | {r['norm_sd']:.2f} | {r['pump_power_pct']:+.1f}% | {r['seed_power_db']:+.2f} dB | {r['noise_db']:+.2f} dB | {r['phase_rad']:+.2f} rad | {r['map_rmse_seeds_only']:.4f} | {r['map_rmse_diagnostic']:.4f} |" for r in lat_rows]
        md += ["", "RMS of the inferred offsets over all 70 val cases, in prior standard deviations (pump power, seed power, noise, phase): " + ", ".join(f"{x:.2f}" for x in lat_all["rms_sd"]) + ".", ""]
    if final:
        A, P = final["arms"], final["paired"]
        md += [f"## FINAL: test (200) and band set (1,000), scored once ({final['meta']['started']} - {final['meta']['finished']}; {final['meta']['shots']} shots, noise seed {final['meta']['noise_seed']})", "",
               "| model | test spec | test map [95% CI] | test map skill | band spec | band map [95% CI] | band map skill | valid (band) | case std test / band |", "|---|---|---|---|---|---|---|---|---|"]
        tags = sorted(final["models"], key=lambda n: order_key(n if not n.startswith("v5_llt") else "v5_llt"))
        rows = [t for t in tags if not t.startswith("v5_llt")]
        for t in rows:
            m = final["models"][t]; a, b = m["test"], m["band"]
            md.append(f"| {nice(t.replace('__diag', '') if False else t) if '__diag' not in t else nice(t.replace('__diag', '').rsplit('_s', 1)[0] + '__diag')} | {a['spec_rmse']:.4f} | {a['map_rmse']:.4f} [{a['ci95']['map_rmse'][0]:.4f}, {a['ci95']['map_rmse'][1]:.4f}] | {a['map_skill']:+.3f} "
                      f"| {b['spec_rmse']:.4f} | {b['map_rmse']:.4f} [{b['ci95']['map_rmse'][0]:.4f}, {b['ci95']['map_rmse'][1]:.4f}] | {b['map_skill']:+.3f} | {b['map_valid_frac']:.2f} | {m['case_std']['test']:.3f} / {m['case_std']['band']:.3f} |")
        if "v5_llt" in A:
            a, b = A["v5_llt"]["test"], A["v5_llt"]["band"]
            md.append(f"| LLᵀ (v5 reference, 3-seed mean, from the v5 scoring) | {a['spec_rmse']:.4f} | {a['map_rmse']:.4f} [{a['ci95_seedmean']['map_rmse'][0]:.4f}, {a['ci95_seedmean']['map_rmse'][1]:.4f}] | {a['map_skill']:+.3f} "
                      f"| {b['spec_rmse']:.4f} | {b['map_rmse']:.4f} [{b['ci95_seedmean']['map_rmse'][0]:.4f}, {b['ci95_seedmean']['map_rmse'][1]:.4f}] | {b['map_skill']:+.3f} | {b['map_valid_frac']:.2f} | - |")
        dcs = final["meta"].get("data_case_std")
        if dcs:
            md += ["", f"Raw case-to-case std of the measured maps: test {dcs['test']:.3f}, band {dcs['band']:.3f}."]
        for base, bl in (("BASE", "BASE"), ("v5_llt", "LLᵀ (3-seed mean)")):
            md += ["", f"### Paired differences vs {bl} (RMSE difference, bootstrap 95% interval over cases; negative = better than {bl})", "",
                   "| model | test spec | test map | band spec | band map |", "|---|---|---|---|---|"]
            for t in rows:
                if f"{t}_minus_{base}_test" not in P:
                    continue
                c = []
                for part in ("test", "band"):
                    for k in ("spec", "map"):
                        q = P[f"{t}_minus_{base}_{part}"][k]
                        c.append(f"{q['diff']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]")
                md.append(f"| {t} | " + " | ".join(c) + " |")
        md.append("")
    open(os.path.join(V7, "metrics_v7.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    C.jdump(dict(val=val, decomposition=dec, data=data_struct, input_condition=cond, s2_winner=win, latent_outliers=lat_rows, latent_summary=lat_all,
                 runs={n: dict(learned=f_["learned"], best_step=f_["best_step"], grad=f_["grad"], sec_per_step=f_["sec_per_step"], args=f_["args"]) for n, f_ in runs.items()},
                 final=final, example_cases=[int(va["idx"][i]) for i in pick], best_s2=best2, best_s3=best3), os.path.join(V7, "metrics_v7.json"))
    print("analysis written:", len(names), "models,", "final" if final else "no final yet", flush=True)


if __name__ == "__main__":
    main()
