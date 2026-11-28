"""v10 analysis: metrics_v10.md / .json and the figures
knee_global.png, knee_regional.png, gates_vs_surprise.png, adaptive_resolution_vs_z.png, latents.png,
example_maps_v10.png (route_ablation.png and surprise_maps.png come from v10_s0.py).
Val numbers from the runs' final.json (1,024 shots); test / band from results_v10/final/results_final.json."""
import os, sys, json, glob, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
from v5_common import ROOT

V10 = os.path.join(ROOT, "results_v10"); RUNS = os.path.join(V10, "runs")
INK, MUTED, BLUE, GREY, RED, ORANGE, GREEN = "#1f2430", "#6b7280", "#3b6fb6", "#9aa3af", "#b4472f", "#c9772b", "#5b8c5a"
KNEE = ["K02", "K04", "K06", "K08", "K12", "K16", "K20", "K39"]
REG_LOW = ["RL1", "RL3", "RL9"]; REG_HIGH = ["RH3", "RH9", "RH27"]
L_M = 385.0; ZS = 134.75


def runs():
    out = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*", "final.json"))):
        n = os.path.basename(os.path.dirname(f))
        if not n.startswith("smoke"):
            out[n] = json.load(open(f, encoding="utf-8"))
    return out


def clean(ax):
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED); ax.grid(color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)


def gf(r):
    v = r.get('gflops_per_case')
    return f'{v:.1f}' if isinstance(v, (int, float)) else '-'


def knee_of(R, names, ref):
    ok = [n for n in names if n in R]
    if ref not in R or not ok:
        return None
    r0 = R[ref]["val_nb"]["map_skill"]
    good = [n for n in ok if R[n]["val_nb"]["map_skill"] >= r0 - 0.005]
    return min(good, key=lambda n: sum(R[n]["n_layers"])) if good else None


def example_maps(dec):
    """Correlation maps for 4 val cases: data and up to 4 models (from the runs' val predictions at 1,024 shots)."""
    D = C.V5Data(); va = D.arrays("val_nb")
    cand = [("S1c (v9 pooled)", os.path.join(ROOT, "results_v7", "runs", "V10_S1c", "predictions.npz"))]
    for lab, n in (("best S1 variant", dec.get("s1", {}).get("best_v10")), ("S3 seed 0", "S3_s0"), ("B (single, width-matched)", "B"), ("K12 (knee)", "K12")):
        if n:
            cand.append((lab + ": " + n, os.path.join(RUNS, n, "predictions.npz")))
    cols = [(lab, np.load(f)["val_map"].astype(np.float64)) for lab, f in cand if os.path.exists(f)][:4]
    if not cols:
        return
    X = va["map"]
    err = np.sqrt(((cols[0][1] - X) ** 2).mean((1, 2)))
    pick = np.argsort(err)[[int(q * (len(err) - 1)) for q in (0.12, 0.37, 0.62, 0.87)]]
    wl = np.asarray(D.ds.corr_wl, dtype=np.float64) + 0.8
    fig, axs = plt.subplots(4, len(cols) + 1, figsize=(2.6 * (len(cols) + 1) + 0.6, 10.4), squeeze=False)
    for r_, i in enumerate(pick):
        for c_, (ttl, Mx) in enumerate([("measured", X)] + cols):
            ax = axs[r_, c_]
            im = ax.imshow(2 * Mx[i] - 1, cmap="RdBu_r", vmin=-1, vmax=1, extent=[wl[0], wl[-1], wl[-1], wl[0]], interpolation="nearest")
            e = "" if c_ == 0 else "\nmap RMSE %.3f" % np.sqrt(((Mx[i] - X[i]) ** 2).mean())
            ax.set_title((ttl.replace(": ", ":\n") if r_ == 0 else ttl.split(":")[0]) + e, fontsize=7.5, color=INK); ax.tick_params(labelsize=6, colors=MUTED)
            if c_ == 0:
                ax.set_ylabel("seeds %.2f / %.2f nm" % (va["seeds"][i, 0], va["seeds"][i, 1]), fontsize=7, color=INK)
            else:
                ax.set_yticklabels([])
            if r_ < 3:
                ax.set_xticklabels([])
    fig.colorbar(im, ax=axs, shrink=0.5, pad=0.015).ax.tick_params(labelsize=7)
    fig.suptitle("Correlation maps for 4 non-band val cases (rows: easy to hard for the S1c control)", fontsize=10, color=INK, x=0.01, y=0.94, ha="left")
    fig.savefig(os.path.join(V10, "example_maps_v10.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


def main():
    R = runs()
    s0 = json.load(open(os.path.join(V10, "s0.json"), encoding="utf-8"))
    dec = json.load(open(os.path.join(V10, "decisions.json"), encoding="utf-8")) if os.path.exists(os.path.join(V10, "decisions.json")) else {}
    fp = os.path.join(V10, "final", "results_final.json")
    fin = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else None
    md = ["# v10 metrics", "", "Val = the 70 non-band val cases at 1,024 shots, best-on-val state. RMSE in the paper's units (maps as (r + 1)/2).", ""]
    # ------------------------------------------------------------------ global knee
    kn = [n for n in KNEE if n in R]
    if kn:
        N = [R[n]["n_layers"][0] for n in kn]
        fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
        axs[0].plot(N, [R[n]["val_nb"]["map_skill"] for n in kn], "-o", color=BLUE, lw=2, ms=5)
        if "K20" in R:
            axs[0].axhspan(R["K20"]["val_nb"]["map_skill"] - 0.005, R["K20"]["val_nb"]["map_skill"] + 0.005, color=GREY, alpha=0.25, lw=0)
        axs[0].set_title("val map skill (band: within 0.005 of N = 20)", fontsize=9, loc="left", color=INK)
        axs[1].plot(N, [R[n]["val_nb"]["spec_rmse"] for n in kn], "-o", color=BLUE, lw=2, ms=5, label="spectrum")
        axs[1].plot(N, [R[n]["val_nb"]["map_rmse"] for n in kn], "-o", color=ORANGE, lw=2, ms=5, label="map")
        axs[1].legend(fontsize=8, frameon=False); axs[1].set_title("val RMSE", fontsize=9, loc="left", color=INK)
        br = [R[n]["sizes"]["routes"][0].get("branch_rms_per_m", np.nan) if "routes" in R[n].get("sizes", {}) else np.nan for n in kn]
        fd = [R[n]["sizes"]["routes"][0].get("filter_dev_per_m", np.nan) if "routes" in R[n].get("sizes", {}) else np.nan for n in kn]
        axs[2].plot(N, br, "-o", color=GREEN, lw=2, ms=5, label="branch output RMS per metre")
        ax2 = axs[2].twinx(); ax2.plot(N, fd, "-s", color=RED, lw=1.5, ms=4, label="learned filter deviation per metre"); ax2.tick_params(labelsize=7, colors=MUTED)
        h1, l1 = axs[2].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); axs[2].legend(h1 + h2, l1 + l2, fontsize=7, frameon=False)
        axs[2].set_title("size of the learned corrections", fontsize=9, loc="left", color=INK)
        dl = [R[n].get("sizes", {}).get("del_res") or np.nan for n in kn]
        axs[3].semilogy(N, dl, "-o", color=INK, lw=1.5, ms=4); axs[3].set_title("relative DEL residual (val)", fontsize=9, loc="left", color=INK)
        for ax in axs:
            clean(ax); ax.set_xlabel("layers N (uniform)", fontsize=8); ax.set_xscale("log", base=2); ax.set_xticks(N); ax.set_xticklabels(N)
        k = knee_of(R, [n for n in kn if n != "K39"], "K20")
        fig.suptitle(f"Global step-size knee: single route, N uniform layers, 2,000 steps from J_s0. N_knee = {R[k]['n_layers'][0] if k else 'n/a'}", fontsize=10, x=0.01, ha="left", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(os.path.join(V10, "knee_global.png"), dpi=150); plt.close(fig)
        md += ["## S0b: global knee (single route, uniform N layers, 2,000 steps, 768 shots, from J_s0's R2)", "",
               "| N | step (m) | val spec | val map | map skill | pattern | branch RMS / m | filter dev / m | DEL | params | GFLOPs / case | s / step |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in kn:
            r = R[n]; v = r["val_nb"]; sz = r.get("sizes", {}); ro = sz.get("routes", [{}])[0]
            md.append(f"| {r['n_layers'][0]} | {L_M / r['n_layers'][0]:.1f} | {v['spec_rmse']:.4f} | {v['map_rmse']:.4f} | {v['map_skill']:+.4f} | {v['pattern_corr']:.3f} | {ro.get('branch_rms_per_m', float('nan')):.4f} | "
                      f"{ro.get('filter_dev_per_m', float('nan')):.4f} | {sz.get('del_res') or float('nan'):.3g} | {r['params']:,} | {r['gflops_per_case']:.1f} | {r['sec_per_step']:.2f} |")
        md += ["", f"N_knee (smallest N with val map skill within 0.005 of N = 20): **{R[k]['n_layers'][0] if k else 'none'}**", ""]
    # ------------------------------------------------------------------ regional knee
    if "RF" in R:
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
        ref = R["RF"]["val_nb"]["map_skill"]
        md += ["## S0c: regional knee (z_s = 135 m; the other region at ~5 m steps)", "", "| run | low region [0, 135 m] layers (step) | high region [135, 385 m] layers (step) | val spec | val map | map skill | GFLOPs / case | s / step |", "|---|---|---|---|---|---|---|---|"]
        for ax, names, nk, reg_len, ttl in ((axs[0], REG_LOW + ["RF"], 0, ZS, "low-entropy region [0, 135 m] coarsened"), (axs[1], REG_HIGH + ["RF"], 1, L_M - ZS, "high-entropy region [135, 385 m] coarsened")):
            ok = [n for n in names if n in R]
            nl = []
            for n in ok:
                zb = np.array(R[n]["spec"]["zb"]) * 1000
                nl.append(int((zb[1:] <= ZS + 1e-6).sum()) if nk == 0 else int((zb[:-1] >= ZS - 1e-6).sum()))
            o = np.argsort(nl)
            stp = [reg_len / nl[i] for i in o]
            ax.plot(stp, [R[ok[i]]["val_nb"]["map_skill"] for i in o], "-o", color=BLUE if nk == 0 else ORANGE, lw=2, ms=5)
            ax.axhspan(ref - 0.005, ref + 0.005, color=GREY, alpha=0.25, lw=0)
            ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50, 100]); ax.set_xticklabels(["5", "10", "20", "50", "100"]); ax.minorticks_off()
            ax.invert_xaxis(); ax.set_xlabel("step size in this region (m)", fontsize=8); ax.set_ylabel("val map skill", fontsize=8)
            ax.set_title(ttl, fontsize=9, loc="left", color=INK); clean(ax)
        for n in REG_LOW + REG_HIGH + ["RF"]:
            if n in R:
                zb = np.array(R[n]["spec"]["zb"]) * 1000; lo = int((zb[1:] <= ZS + 1e-6).sum()); hi = len(zb) - 1 - lo; v = R[n]["val_nb"]
                md.append(f"| {n} | {lo} ({ZS / lo:.1f} m) | {hi} ({(L_M - ZS) / hi:.1f} m) | {v['spec_rmse']:.4f} | {v['map_rmse']:.4f} | {v['map_skill']:+.4f} | {R[n]['gflops_per_case']:.1f} | {R[n]['sec_per_step']:.2f} |")
        kl = knee_of(R, REG_LOW, "RF"); kh = knee_of(R, REG_HIGH, "RF")
        fig.suptitle(f"Regional knee (band: within 0.005 of 5 m steps everywhere). Low region knee: {kl or 'none in range'}; high region knee: {kh or 'none in range'}", fontsize=10, x=0.01, ha="left", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(V10, "knee_regional.png"), dpi=150); plt.close(fig)
        md += ["", f"Regional knee: low-entropy region {kl or 'none in range'}, high-entropy region {kh or 'none in range'} (within 0.005 of RF).", ""]
    # ------------------------------------------------------------------ S1 usage vs surprise
    S = s0["surprise"]; ben = np.array(S["signals"]["benefit"]); loc = np.array(S["signals"]["disagree_local"])
    use_rows = []
    gv = [n for n in R if R[n]["spec"]["mode"] in ("cfr", "adapt") and R[n].get("usage")]
    if gv:
        fig, axs = plt.subplots(len(gv), 3, figsize=(15, 3.1 * len(gv)), squeeze=False)
        for i, n in enumerate(gv):
            u = R[n]["usage"]; sp = R[n]["spec"]
            Kc = sp["coarse"]; zc = np.linspace(0, L_M, Kc + 1)
            use = np.array(u["gates"]) if sp["mode"] == "cfr" else (np.array(u["exp_steps"]) - 1) / (sp["opts"][-1] - 1)
            sur = np.array(u["surprise"])
            # S0 signals on the 20 x 19.25 m grid, averaged into the coarse segments
            seg = np.clip((np.arange(20) + 0.5) * 19.25 // (L_M / Kc), 0, Kc - 1).astype(int)
            s0loc = np.stack([np.log(loc[seg == k]).mean(0) for k in range(Kc)]); s0ben = np.stack([ben[seg == k].mean(0) for k in range(Kc)])
            r_on = spearmanr(use.ravel(), sur.ravel())[0] if use.size > 2 else float("nan")
            r_s0 = spearmanr(use.ravel(), s0loc.ravel())[0] if use.size > 2 else float("nan")
            r_b = spearmanr(use.ravel(), s0ben.ravel())[0] if use.size > 2 else float("nan")
            use_rows.append((n, r_on, r_s0, r_b, float(use.mean())))
            for j, (v, t, cm) in enumerate(((use, "usage (gate / fraction of extra sub-steps)", "magma"), (sur, "online surprise (log local disagreement)", "viridis"), (s0ben, "S0 local benefit (L1)", "RdBu_r"))):
                ax = axs[i, j]
                kw = dict(vmin=-np.abs(v).max(), vmax=np.abs(v).max()) if cm == "RdBu_r" else {}
                im = ax.imshow(v.T, aspect="auto", extent=[0, L_M, 7.5, -0.5], cmap=cm, **kw)
                ax.axvline(ZS, color=RED, ls="--", lw=1); ax.set_title(f"{n}: {t}", fontsize=8.5, loc="left", color=INK)
                ax.set_yticks(range(8)); ax.set_yticklabels([f"{e:.1f}" for e in S["band_edges_nm"][:8]], fontsize=7); ax.tick_params(labelsize=7)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
            axs[i, 0].set_ylabel(f"rank corr: online {r_on:+.2f}, S0 {r_s0:+.2f}, benefit {r_b:+.2f}", fontsize=7.5)
        for ax in axs[-1]:
            ax.set_xlabel("position along the fibre (m)", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(V10, "gates_vs_surprise.png"), dpi=130); plt.close(fig)
        ad = [n for n in gv if R[n]["spec"]["mode"] == "adapt"]
        if ad:
            fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
            for n in ad:
                sp = R[n]["spec"]; Kc = sp["coarse"]; zc = np.linspace(0, L_M, Kc + 1)
                e = np.array(R[n]["usage"]["exp_steps"])
                axs[0].step(np.r_[zc[:-1], zc[-1]], np.r_[e.mean(1), e.mean(1)[-1]], where="post", lw=2, label=n)
                for b in range(8):
                    axs[1].plot(0.5 * (zc[:-1] + zc[1:]), e[:, b], "-o", ms=3, lw=1, label=f"{S['band_edges_nm'][b]:.1f} nm" if n == ad[0] else None)
            for ax, t in ((axs[0], "expected sub-steps per coarse segment (mean over bands)"), (axs[1], "by band")):
                ax.axvline(ZS, color=RED, ls="--", lw=1); ax.set_xlabel("position (m)", fontsize=8); ax.set_title(t, fontsize=9, loc="left", color=INK); clean(ax)
            axs[0].legend(fontsize=7, frameon=False); axs[1].legend(fontsize=6.5, frameon=False, ncol=2)
            fig.tight_layout(); fig.savefig(os.path.join(V10, "adaptive_resolution_vs_z.png"), dpi=150); plt.close(fig)
        md += ["## S1 / S2.5: does usage follow surprise? (rank correlation of usage per segment and band)", "",
               "| run | mean usage | vs online surprise | vs S0 local disagreement | vs S0 local benefit |", "|---|---|---|---|---|"]
        md += [f"| {n} | {m_:.3f} | {a_:+.2f} | {b_:+.2f} | {c_:+.2f} |" for n, a_, b_, c_, m_ in use_rows]
        md.append("")
    # ------------------------------------------------------------------ all runs table
    md += ["## Every v10 run (val, 1,024 shots)", "", "| run | mode | layers | val spec | val map | map skill | aligned spec / map | pattern | params | GFLOPs / case | s / step | best step |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in R.items():
        v = r["val_nb"]
        md.append(f"| {n} | {r['spec']['mode']} | {'+'.join(str(x) for x in r['n_layers'])} | {v['spec_rmse']:.4f} | {v['map_rmse']:.4f} | {v['map_skill']:+.4f} | {v['al_spec_rmse']:.4f} / {v['al_map_rmse']:.4f} | "
                  f"{v['pattern_corr']:.3f} | {r['params']:,} | {r['gflops_per_case']:.1f} | {r['sec_per_step']:.2f} | {r['best_step']} / {r['steps']} |")
        if "val_nb_diagnostic" in r:
            d = r["val_nb_diagnostic"]
            md.append(f"| {n} (diagnostic: latents from the measured spectrum) | | | {d['spec_rmse']:.4f} | {d['map_rmse']:.4f} | {d['map_skill']:+.4f} | | {d['pattern_corr']:.3f} | | | | |")
    md.append("")
    # ------------------------------------------------------------------ latents
    lat = [n for n in R if "latents" in R[n]]
    if lat:
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
        for j, (nm, sd) in enumerate((("offset (px)", 0.5), ("jitter scale", 0.3), ("gain", 0.05))):
            for n in lat:
                z = np.array(R[n]["latents"]["z_val"])[:, j]
                axs[j].hist(z, bins=20, alpha=0.7, label=n)
            axs[j].axvline(-sd, color=GREY, ls=":"); axs[j].axvline(sd, color=GREY, ls=":")
            axs[j].set_title(f"{nm} on the 70 val cases (prior sd {sd})", fontsize=9, loc="left", color=INK); clean(axs[j])
        axs[0].legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(V10, "latents.png"), dpi=150); plt.close(fig)
        md += ["## S2 (D2) latents", ""] + [f"- {n}: RMS of the encoder means in prior sd (offset, jitter scale, gain): {', '.join(f'{x:.3f}' for x in R[n]['latents']['rms_prior_sd'])}" for n in lat] + [""]
    if dec:
        md += ["## Decisions", "", "```", json.dumps(dec, indent=1)[:6000], "```", ""]
    # ------------------------------------------------------------------ final
    if fin:
        Mo, P = fin["models"], fin["paired"]
        md += [f"## FINAL: test (200) and band set (1,000), scored once ({fin['meta']['started']} – {fin['meta']['finished']}, {fin['meta']['shots']} shots, noise seed {fin['meta']['noise_seed']})", "",
               "| model | test spec | test map [95% CI] | test map skill | band spec | band map [95% CI] | band map skill | valid (band) | params | GFLOPs / case |", "|---|---|---|---|---|---|---|---|---|---|"]
        for t, r in Mo.items():
            a, b = r["test"], r["band"]
            md.append(f"| {t} | {a['spec_rmse']:.4f} | {a['map_rmse']:.4f} [{a['ci95']['map_rmse'][0]:.4f}, {a['ci95']['map_rmse'][1]:.4f}] | {a['map_skill']:+.3f} | {b['spec_rmse']:.4f} | "
                      f"{b['map_rmse']:.4f} [{b['ci95']['map_rmse'][0]:.4f}, {b['ci95']['map_rmse'][1]:.4f}] | {b['map_skill']:+.3f} | {b['map_valid_frac']:.2f} | {r.get('params', '-')} | {gf(r)} |")
        for rn in ("S1c", "B", "v9_L1"):
            rows = [t for t in Mo if f"{t}_minus_{rn}_test" in P]
            if not rows:
                continue
            md += ["", f"### Paired differences vs {rn} (raw RMSE, bootstrap 95% interval over cases; negative = better)", "", "| model | test spec | test map | band spec | band map |", "|---|---|---|---|---|"]
            for t in rows:
                c = [f"{P[f'{t}_minus_{rn}_{part}'][k]['diff']:+.4f} [{P[f'{t}_minus_{rn}_{part}'][k]['lo']:+.4f}, {P[f'{t}_minus_{rn}_{part}'][k]['hi']:+.4f}]" for part in ("test", "band") for k in ("spec", "map")]
                md.append(f"| {t} | " + " | ".join(c) + " |")
        md.append("")
    try:
        example_maps(dec)
    except Exception as e:
        print("example maps failed:", repr(e))
    open(os.path.join(V10, "metrics_v10.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    C.jdump(dict(runs={n: dict(val_nb=r["val_nb"], spec={k: v for k, v in r["spec"].items() if k != "zb"}, n_layers=r["n_layers"], params=r["params"], gflops_per_case=r["gflops_per_case"],
                                sec_per_step=r["sec_per_step"], best_step=r["best_step"], usage=r.get("usage"), sizes=r.get("sizes")) for n, r in R.items()},
                 usage_vs_surprise=use_rows, s0=s0, decisions=dec, final=fin), os.path.join(V10, "metrics_v10.json"))
    print("analysis written:", len(R), "runs", "final" if fin else "no final yet", flush=True)


if __name__ == "__main__":
    main()
