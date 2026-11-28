"""v3 analysis: metrics table and plots.  Reads test numbers only from results_v3/test_results.json
(written once by v3_final.py); everything else is val.

    python src/v3_analyze.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results_v2"); V3 = os.path.join(ROOT, "results_v3")
LABEL = {"SIGMA_3K": "Sigma cone, 2,989 cases", "LNA": "LNA, end to end", "SIGMA": "Sigma-point cone (65 paths)", "SIGMA_PLUS": "Sigma cone + technical-noise columns",
         "MC65": "ABC, 65 random shots (matched control)"}
COL = {"SIGMA_3K": "#000000", "LNA": "#cc79a7", "SIGMA": "#0072b2", "SIGMA_PLUS": "#56b4e9", "MC65": "#d55e00", "ABC": "#009e73", "MLP": "#e69f00"}


def J(*p):
    p = os.path.join(*p)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    s0 = J(V3, "stage0_val.json"); test = J(V3, "test_results.json") or {}
    v2f = [J(V2, f"mlp_s{s}", "final.json") for s in range(3)]
    mlp_val = (np.mean([f["val_spec_rmse"] for f in v2f]), np.mean([f["val_map_rmse"] for f in v2f]))
    S = s0["_summary"]
    f4 = lambda x: "—" if x is None else f"{x:.4f}"
    tget = lambda name, k: (test.get(name) or {}).get(k)
    rows = []
    ta = (test.get("ABC_v2") or {}).get("summary")
    g2 = [np.load(os.path.join(V2, f"ABC_s{s}", "gradnorms.npy"))[:, 1] for s in range(3)]
    ly = J(V2, "lyapunov.json")
    rows.append(["v2 ABC, 2048 shots (3 seeds)", f4(S["spec_rmse_by_shots"]["2048"]), f4(S["map_rmse_by_shots"]["2048"]),
                 f4(ta and ta["spec_rmse_by_shots"]["2048"]), f4(ta and ta["map_rmse_by_shots"]["2048"]),
                 f"{np.mean([np.nanmedian(g) for g in g2]):.3g}", f"{100*np.mean([(g > 1e3).mean() for g in g2]):.1f}%",
                 f"{np.mean([ly[f'ABC_s{s}:last']['log_growth_final'] for s in range(3)]):.1f}"])
    rows.append(["v2 ABC, infinite shots (extrapolated e0)", f4(S["spec_e0_mean"]), f4(S["map_e0_mean"]),
                 f4(ta and ta["spec_e0_mean"]), f4(ta and ta["map_e0_mean"]), "", "", ""])
    fins = {}
    for name in ("LNA", "SIGMA", "SIGMA_PLUS", "MC65"):
        f = J(V3, name, "final.json")
        if not f:
            continue
        fins[name] = f
        g = f["grad"]
        rows.append([LABEL[name] + " (1 seed)", f4(f["val_spec_rmse"]), f4(f["val_map_rmse"]), f4(tget(name, "test_spec_rmse")),
                     f4(tget(name, "test_map_rmse")), f"{g['median']:.3g}", f"{100*g['frac_gt_1e3']:.1f}%", f"{f['chaos_log_growth']:.1f}"])
        if "val_map_rmse_mc2048" in f:
            rows.append(["  same parameters, run with 2048 MC shots", f4(f["val_spec_rmse_mc2048"]), f4(f["val_map_rmse_mc2048"]),
                         f4(tget(name, "test_spec_rmse_mc2048")), f4(tget(name, "test_map_rmse_mc2048")), "", "", ""])
        if "val_map_rmse_65" in f:
            rows.append(["  same parameters, run with 65 MC shots", f4(f["val_spec_rmse_65"]), f4(f["val_map_rmse_65"]),
                         f4(tget(name, "test_spec_rmse_65")), f4(tget(name, "test_map_rmse_65")), "", "", ""])
    # ---- 2,989-case rows
    f3 = J(V3, "SIGMA_3K", "final.json")
    if f3:
        v2t = J(V2, "test_results.json"); lc = J(V2, "LC_n3000", "final.json")
        g = f3["grad"]
        rows.append(["**2,989 training cases**", "", "", "", "", "", "", ""])
        rows.append(["Sigma-point cone, 2,989 cases (1 seed)", f4(f3["val_spec_rmse"]), f4(f3["val_map_rmse"]), f4(tget("SIGMA_3K", "test_spec_rmse")),
                     f4(tget("SIGMA_3K", "test_map_rmse")), f"{g['median']:.3g}", f"{100*g['frac_gt_1e3']:.1f}%", f"{f3['chaos_log_growth']:.1f}"])
        rows.append(["  same parameters, run with 2048 MC shots", f4(f3["val_spec_rmse_mc2048"]), f4(f3["val_map_rmse_mc2048"]),
                     f4(tget("SIGMA_3K", "test_spec_rmse_mc2048")), f4(tget("SIGMA_3K", "test_map_rmse_mc2048")), "", "", ""])
        gl = np.load(os.path.join(V2, "LC_n3000", "gradnorms.npy"))[:, 1]
        rows.append(["v2 ABC, Monte Carlo training, 2,989 cases (1 seed, 1024 shots)", f4(lc["val_spec_rmse"]), f4(lc["val_map_rmse"]),
                     f4(v2t["LC_n3000"]["test_spec_rmse"]), f4(v2t["LC_n3000"]["test_map_rmse"]), f"{np.nanmedian(gl):.3g}",
                     f"{100*(gl > 1e3).mean():.1f}%", f"{ly['LC_n3000:last']['log_growth_final']:.1f}"])
        m3 = [J(V2, f"mlp_n3000_s{s}", "final.json") for s in range(3)]
        rows.append(["MLP, 2,989 cases (v2, 3 seeds)", f4(np.mean([x["val_spec_rmse"] for x in m3])), f4(np.mean([x["val_map_rmse"] for x in m3])),
                     f4(np.mean([v2t[f"mlp_n3000_s{s}"]["test_spec_rmse"] for s in range(3)])),
                     f4(np.mean([v2t[f"mlp_n3000_s{s}"]["test_map_rmse"] for s in range(3)])), "", "", ""])
        rows.append(["**300 training cases (reference)**", "", "", "", "", "", "", ""])
    tm = test.get("MLP_v2")
    rows.append(["MLP, 300 cases (v2, 3 seeds)", f4(mlp_val[0]), f4(mlp_val[1]), f4(tm and tm["test_spec_rmse"]), f4(tm and tm["test_map_rmse"]), "", "", ""])
    hdr = ["model", "val spectrum", "val map", "test spectrum", "test map", "median ‖g‖", "steps with ‖g‖ > 1e3", "chaos score"]
    md = "| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)
    extra = (f"\n\nStage 0 (val, mean of 3 ABC seeds): map RMSE by shots {json.dumps({k: round(v, 4) for k, v in S['map_rmse_by_shots'].items()})}; "
             f"e0 = {S['map_e0_mean']:.4f} ± {S['map_e0_std']:.4f}; with the {S['data_floor']} data noise floor removed: "
             f"{S['map_e0_noise_corrected_mean']:.4f}.\n\nChaos score = log growth of a small in-band perturbation through the trained network "
             f"(physical fibre model: 4.9).  RMSE on [0,1] scales.  New v3 models are 1 seed each.\n")
    open(os.path.join(V3, "metrics_v3.md"), "w", encoding="utf-8").write("# v3 metrics\n\n" + md + extra)
    json.dump(dict(rows=rows, header=hdr), open(os.path.join(V3, "metrics_v3.json"), "w"), indent=1)
    print(md + extra)

    # ---- sigma_vs_shots.png
    names = [f"ABC_s{s}" for s in range(3)]
    shots = [r["shots"] for r in s0[names[0]]["rows"]]
    y = [np.mean([np.sqrt(s0[n]["rows"][i]["map_mse"]) for n in names]) for i in range(len(shots))]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(shots, y, "o-", c=COL["ABC"], label="v2 ABC, Monte Carlo with N shots")
    ax.axhline(S["map_e0_mean"], c=COL["ABC"], ls=":", lw=1.2, label="v2 ABC, infinite-shot extrapolation")
    for name, f in fins.items():
        if name == "MC65":
            ax.plot([65, 2048], [f["val_map_rmse_65"], f["val_map_rmse_2048"]], "s--", c=COL[name], label=LABEL[name] + ", evaluated at 65 / 2048 shots")
        elif name != "LNA":      # LNA is off this scale (0.117) and uses 595 columns, not 65 paths
            ax.plot([65 if name == "SIGMA" else 74], [f["val_map_rmse"]], "D", c=COL[name], ms=8, label=LABEL[name] + " (deterministic)")
    ax.axhline(mlp_val[1], c=COL["MLP"], lw=1.5, label="MLP (300 cases)")
    ax.set_xscale("log"); ax.set_xlabel("paths or shots per case"); ax.set_ylabel("val map RMSE")
    ax.set_title("Map error: 65 sigma points vs random shots")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=7.5)
    plt.tight_layout(); plt.savefig(os.path.join(V3, "sigma_vs_shots.png"), dpi=110); plt.close()

    # ---- example maps, 4 val cases
    cache = np.load(os.path.join(ROOT, "results", "data_cache.npz"))
    pos = {int(i): j for j, i in enumerate(cache["sel"])}
    data = (cache["maps"][[pos[int(i)] for i in cache["val"]]] + 1) / 2
    cols = [("measured", data)]
    p = os.path.join(V2, "ABC_s0", "predictions.npz")
    cols.append(("v2 ABC (1024 shots)", np.load(p)["val_map"]))
    if f3:
        fins["SIGMA_3K"] = f3
    for name in fins:
        cols.append((LABEL[name].split(" (")[0].replace(", end to end", ""), np.load(os.path.join(V3, name, "predictions.npz"))["val_map"]))
    cols.append(("MLP", np.load(os.path.join(V2, "mlp_s0", "predictions.npz"))["val_map"]))
    cases = [0, 25, 50, 75]
    fig, ax = plt.subplots(len(cases), len(cols), figsize=(2.3 * len(cols), 2.3 * len(cases)))
    for i, c in enumerate(cases):
        for j, (lab, arr) in enumerate(cols):
            im = ax[i, j].imshow(arr[c] * 2 - 1, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(lab, fontsize=8)
            if j == 0:
                ax[i, j].set_ylabel(f"val case {c}", fontsize=8)
            if j > 0:
                e = np.sqrt(((arr[c] - data[c]) ** 2).mean())
                ax[i, j].text(2, 74, f"{e:.3f}", fontsize=7, color="k", bbox=dict(fc="w", ec="none", alpha=0.7, pad=1))
    fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01, label="Pearson correlation")
    fig.suptitle("Correlation maps, 4 validation cases (number = RMSE vs measured, [0,1] scale)", fontsize=9, y=0.92)
    plt.savefig(os.path.join(V3, "maps_val_v3.png"), dpi=110, bbox_inches="tight"); plt.close()

    # ---- lna_vs_mc.png (redrawn with both physics variants)
    ut = J(V3, "unit_tests.json")
    if ut and "lna_vs_mc" in ut:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for key, ls, lab in (("lna_vs_mc", "-", "ABC as trained"), ("lna_vs_mc_corrections_off", "--", "learned corrections off")):
            if key not in ut:
                continue
            R = ut[key]["rows"]; z = [r["z_m"] for r in R]
            ax[0].semilogy(z, [r["lnaall_map"] for r in R], "o" + ls, c="#0072b2", ms=4, label=f"LNA vs MC, {lab}")
            if key == "lna_vs_mc":
                ax[0].semilogy(z, [r["lna128_map"] for r in R], "s:", c="#cc79a7", ms=3, label="LNA with the top-128-bin basis")
                ax[0].semilogy(z, [r["mc_mc_map"] for r in R], "-", c="0.5", label="MC vs MC (shot-noise floor)")
            ax[1].semilogy(z, [r["lnaall_spec_ratio"] for r in R], "o" + ls, c="#0072b2", ms=4, label=lab)
        zs = ut["lna_vs_mc"]["z_star_layer_allbins"] * 2.5
        for a in ax:
            a.axvline(zs, c="#b03a2e", lw=1); a.set_xlabel("propagation distance (m)"); a.spines[["top", "right"]].set_visible(False)
        ax[0].text(zs + 5, 0.3, f"z* = {zs:.1f} m", color="#b03a2e", fontsize=8)
        ax[1].axhline(1, c="0.5", lw=1)
        ax[0].set_ylabel("map RMSE between LNA and Monte Carlo"); ax[0].set_title("Correlation map: LNA vs 4096-shot Monte Carlo")
        ax[1].set_ylabel("LNA / MC detected power"); ax[1].set_title("Mean detected power: LNA relative to Monte Carlo")
        ax[0].legend(frameon=False, fontsize=7.5); ax[1].legend(frameon=False, fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(V3, "lna_vs_mc.png"), dpi=110); plt.close()


if __name__ == "__main__":
    main()
