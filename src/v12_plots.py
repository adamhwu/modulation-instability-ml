"""v12 plots: residual_budget.png, controls.png, r2_learning_curve.png, r2_by_region.png, g3_importance.png.

    python src/v12_plots.py
"""
import os, sys, json, glob, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L

INK, MUTED, BLUE, GREY, RED, ORANGE, GREEN = "#1f2430", "#6b7280", "#3b6fb6", "#9aa3af", "#b4472f", "#c9772b", "#5b8c5a"
PURPLE, TEAL, LIGHT = "#7a5ea8", "#2f8f8f", "#d9dde3"
SEG = [("bias", "constant bias", "#8c6d46"), ("G1", "G1 seeds", BLUE), ("G2", "G2 + case index", TEAL), ("G3", "G3 + sequence", GREEN),
       ("G4", "G4 + previous residuals (online)", ORANGE), ("G5", "G5 + own measurement (diagnostic)", PURPLE), ("mc", "model sampling noise", RED), ("rem", "unexplained", LIGHT)]
MODEL_COL = {"knn": TEAL, "gbt": BLUE, "mlp": ORANGE, "knn+gbt": "#244f8a", "knn+mlp": "#8a4f12"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titlelocation": "left"})


def jl(name):
    p = os.path.join(L.V12, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def units(prefix):
    out = {}
    for f in glob.glob(os.path.join(L.OUT, prefix + "*.json")):
        out[os.path.basename(f)[:-5]] = json.load(open(f, encoding="utf-8"))
    return out


def budget_plot(B):
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    bases = [b for b in ("L1", "S3", "LLT", "BR") if b in B["bases"]]
    lab = dict(L1="v9 physics L1", S3="v10 physics S3", LLT="v5 LLᵀ (3 seeds)", BR="v9 16-head bridge\n(no G4: pool only)")
    for ax, tgt, ttl in ((axs[0], "spec", "Spectrum residual"), (axs[1], "map", "Map residual (off-diagonal)")):
        for i, b in enumerate(bases):
            r = B["bases"][b][tgt]; inc = r["schemes"]["blocked"]["increments"]
            vals = dict(bias=max(r["bias"], 0.0), mc=r["mc_share"], **{g: max(inc.get(g, {}).get("share", 0.0), 0.0) for g in L.GROUPS})
            vals["rem"] = max(1 - sum(vals.values()), 0.0)
            x0 = 0.0
            for key, name, col in SEG:
                w = vals[key]
                ax.barh(i, w, left=x0, color=col, height=0.62, edgecolor="white", linewidth=1.0, hatch="///" if key == "G5" else None, label=name if i == 0 else None)
                if w >= 0.04:
                    ax.text(x0 + w / 2, i, f"{100 * w:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if key not in ("rem",) else INK)
                x0 += w
            w = r["schemes"]["blocked"].get("G4w")
            if w:
                xw = vals["bias"] + sum(vals[g] for g in ("G1", "G2", "G3", "G4")) + w["extra_share"]
                ax.plot([xw], [i - 0.42], marker="v", color=ORANGE, ms=7, mec="white", mew=0.8, ls="none", label="online incl. residual windows (G4w)" if i == 0 else None)
            E2 = r["E2"]; fl = B["floors"][tgt]
            for fv, ls in ((fl["seeds_only"], "-"), (fl["near_0_10"], ":")):
                s = 1 - fv ** 2 / E2
                ax.plot([s, s], [i - 0.38, i + 0.38], color=INK, lw=1.4, ls=ls)
            ax.text(1.01, i, f"rms {r['rms']:.4f}", va="center", fontsize=7.5, color=MUTED, transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(bases))); ax.set_yticklabels([lab[b] for b in bases]); ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_xlabel("share of the residual's mean square")
        ax.set_title(ttl)
    h, l = axs[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK, lw=1.4), plt.Line2D([], [], color=INK, lw=1.4, ls=":")]
    l += ["pair floor, seeds only (right of the line = floor²)", "pair floor, repeats ≤ 10 cases apart"]
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Where the residual variance goes (15,000 unseen cases; blocked 5-fold CV; best residual model per feature group)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 0.97, 1)); fig.savefig(os.path.join(L.V12, "residual_budget.png"), dpi=140, bbox_inches="tight"); plt.close(fig)


def controls_plot():
    U = units("r1_")
    if not U:
        return
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), gridspec_kw=dict(width_ratios=[1.2, 1.4, 1.1]))
    ax = axs[0]
    groups = ["G1", "G2", "G3", "G4"]
    ms_ = ("knn", "gbt", "mlp", "knn+gbt", "knn+mlp")
    for j, m in enumerate(ms_):
        ys = [U.get(f"r1_neg_{m}_{g}_blocked", {}).get("spec", {}).get("r2", np.nan) for g in groups]
        lo = [U.get(f"r1_neg_{m}_{g}_blocked", {}).get("spec", {}).get("r2_fold_min", np.nan) for g in groups]
        hi = [U.get(f"r1_neg_{m}_{g}_blocked", {}).get("spec", {}).get("r2_fold_max", np.nan) for g in groups]
        x = np.arange(4) + (j - 2) * 0.15
        ax.errorbar(x, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt="o", color=MODEL_COL[m], ms=4.5, capsize=2, lw=1, label=m.upper())
    for gi, g in enumerate(groups):
        null = [U[k]["spec"]["r2"] for k in U if k.startswith("r1_perm") and k.endswith(f"_gbt_{g}_blocked")]
        if null:
            ax.fill_between([gi - 0.4, gi + 0.4], np.percentile(null, 2.5), np.percentile(null, 97.5), color=LIGHT, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(groups); ax.set_ylabel("held-out R² (blocked)")
    ax.set_title("Negative control: Gaussian noise\n(grey: 95% band of 20 permutation nulls, GBT)"); ax.legend(frameon=False, fontsize=7.5)
    ax = axs[1]
    spec = [("pa", "G1", "blocked", "(a) seeds → G1"), ("pc", "G3", "blocked", "(c) seed jump → G3"), ("pb", "G2", "random", "(b) index → G2, random folds"),
            ("pb", "G4", "blocked", "(b) index → G4, blocked"), ("pb", "G2", "blocked", "(b) index → G2, blocked")]
    cols = [BLUE, GREEN, TEAL, ORANGE, GREY]
    for (kind, g, sc, lab), col in zip(spec, cols):
        for mk, m in (("o", "gbt"), ("s", "mlp"), ("^", "knn")):
            xs, ys = [], []
            for s in (5, 10, 20):
                a = U.get(f"r1_{kind}{s}_{m}_{g}_{sc}"); o = U.get(f"r1_orig_{m}_{g}_{sc}")
                if a and o:
                    gain = a["spec"]["r2"] * a["sst_total"] - o["spec"]["r2"] * o["sst_total"]
                    xs.append(s); ys.append(gain / a["inj_var"])
            if xs:
                ax.plot(xs, ys, marker=mk, color=col, lw=1.2, ms=5, label=f"{lab}" if m == "gbt" else None)
    ax.axhline(1, color=INK, lw=0.8, ls="--"); ax.axhline(0, color=MUTED, lw=0.8); ax.set_ylim(-1.0, 1.1)
    ax.set_xticks([5, 10, 20]); ax.set_xlabel("injected share of the residual variance (%)"); ax.set_ylabel("recovered / injected variance")
    ax.set_title("Positive controls (○ GBT, □ MLP, △ k-NN)"); ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax = axs[2]
    for j, m in enumerate(ms_):
        ys = [U.get(f"r1_orig_{m}_{g}_blocked", {}).get("spec", {}).get("r2", np.nan) for g in groups]
        yr = [U.get(f"r1_orig_{m}_{g}_random", {}).get("spec", {}).get("r2", np.nan) for g in groups]
        x = np.arange(4) + (j - 2) * 0.15
        ax.plot(x, ys, "o", color=MODEL_COL[m], ms=5, label=f"{m.upper()}")
        if np.isfinite(yr).any():
            ax.plot(x, yr, "o", mfc="white", color=MODEL_COL[m], ms=5)
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels(groups); ax.set_ylabel("held-out R²"); ax.set_ylim(-0.15, 0.2)
    ax.set_title("Real L1 spectrum residuals (● blocked, ○ random)"); ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(L.V12, "controls.png"), dpi=140, bbox_inches="tight"); plt.close(fig)


def learning_plot():
    U = units("r4_")
    if not U:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    lines = [("L1", "knn", "G1", "-", 1.0), ("L1", "gbt", "G1", "-", 1.0), ("L1", "mlp", "G1", "-", 1.0), ("L1", "knn+gbt", "G1", "-", 1.0), ("L1", "knn+mlp", "G1", "-", 1.0),
             ("L1", "gbt", "G3", "--", 1.0), ("L1", "mlp", "G3", "--", 1.0), ("L1", "knn+gbt", "G3", "--", 1.0), ("L1", "knn+mlp", "G3", "--", 1.0),
             ("S3", "knn", "G1", ":", 0.8), ("LLT", "knn", "G1", "-.", 0.8)]
    for ax, tgt in zip(axs, ("spec", "map")):
        for base, m, g, ls, al in lines:
            key = (lambda r: r.get("map_pc20", r["map"])) if tgt == "map" else (lambda r: r["spec"])      # maps: 20-component values at every size
            pts = sorted((r["n"], key(r)["r2"]) for k, r in U.items() if k.startswith(f"r4_{base}_{m}_{g}_") and tgt in r)
            if len(pts) >= 2:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker="o", ms=3.5, color=MODEL_COL[m], lw=1.3, alpha=al,
                        label=f"{base} {m.upper()} {g}")
        ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks([2000, 5000, 10000, 15000]); ax.set_xticklabels(["2k", "5k", "10k", "15k"])
        ax.axhline(0, color=MUTED, lw=0.8); ax.set_xlabel("residual-pool cases"); ax.set_ylabel("held-out R² (blocked)")
        ax.set_title("Spectrum residual" if tgt == "spec" else "Map residual (20-component representation)")
    axs[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(); fig.savefig(os.path.join(L.V12, "r2_learning_curve.png"), dpi=140, bbox_inches="tight"); plt.close(fig)


def region_plot(B):
    U = units("r2_L1_")
    if not U:
        return
    import data as DM
    wl = np.asarray(DM.load_cache()["corr_wl"]).ravel() + 0.8
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1.0]))
    ax = axs[0]
    inc = B["bases"]["L1"]["spec"]["schemes"]["blocked"]["increments"]
    for g, col in (("G1", BLUE), ("G3", GREEN), ("G4", ORANGE), ("G5", PURPLE)):
        if g in inc:
            r = U.get(f"r2_L1_{inc[g]['best_model']}_{g}_blocked")
            if r and r["spec"]["r2_comp"]:
                ax.plot(wl, r["spec"]["r2_comp"], color=col, lw=1.4, label=f"{g} ({inc[g]['best_model'].upper()})")
    ax.axhline(0, color=MUTED, lw=0.8); ax.axvspan(wl.min(), 1559.0, color=LIGHT, alpha=0.5, lw=0)
    ax.text(1557.0, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 0.1, "pump edge", fontsize=7.5, color=MUTED)
    ax.set_xlabel("wavelength (nm, corrected axis)"); ax.set_ylabel("held-out R² per pixel (blocked)"); ax.invert_xaxis()
    ax.set_title("L1 spectrum residual: explained share per pixel"); ax.legend(frameon=False, fontsize=7.5)
    ax = axs[1]
    minc = B["bases"]["L1"]["map"]["schemes"]["blocked"]["increments"]
    g = "G4" if "G4" in minc else "G1"
    r = U.get(f"r2_L1_{minc[g]['best_model']}_{g}_blocked")
    if r:
        Mx = np.full((8, 8), np.nan); k = 0
        for p in range(8):
            for q in range(p, 8):
                Mx[p, q] = Mx[q, p] = r["map"]["r2_groups"][k]; k += 1
        bl = [f"{wl[b[-1]]:.1f}" for b in L.BANDS]
        im = ax.imshow(Mx, cmap="Oranges", vmin=0, vmax=max(0.05, np.nanmax(Mx)))
        ax.set_xticks(range(8)); ax.set_yticks(range(8)); ax.set_xticklabels(bl, rotation=60, fontsize=7); ax.set_yticklabels(bl, fontsize=7)
        for p in range(8):
            for q in range(8):
                ax.text(q, p, f"{Mx[p, q]:.2f}", ha="center", va="center", fontsize=6, color=INK)
        fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(labelsize=7)
        ax.set_xlabel("band (nm, lower edge)", fontsize=8); ax.set_ylabel("band (nm, lower edge)", fontsize=8)
        ax.set_title(f"L1 map residual: R² per band block ({g}, {minc[g]['best_model'].upper()})")
    fig.tight_layout(); fig.savefig(os.path.join(L.V12, "r2_by_region.png"), dpi=140, bbox_inches="tight"); plt.close(fig)


def importance_plot():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, g in zip(axs, ("G3", "G4")):
        r = jl(os.path.join("r2", f"r2_L1_gbt_{g}_blocked.json"))
        if not r or "perm_sse" not in r["info"]:
            continue
        base = np.array(r["info"]["base_sse"]); ks = L.K_SPEC_GBT
        n = r["n"]
        rows = []
        for nm, v in r["info"]["perm_sse"].items():
            d = np.array(v) - base
            ds_ = d[:ks].sum() / (r["spec"]["sst_mse"] * n * 82); dm_ = d[ks:].sum() / (r["map"]["sst_mse"] * n * 3003)
            rows.append((nm, ds_, dm_))
        rows.sort(key=lambda t: -t[1])
        y = np.arange(len(rows))
        ax.barh(y - 0.2, [t[1] for t in rows], height=0.38, color=BLUE, label="spectrum")
        ax.barh(y + 0.2, [t[2] for t in rows], height=0.38, color=ORANGE, label="map")
        ax.set_yticks(y); ax.set_yticklabels([t[0].replace("_", " ") for t in rows], fontsize=8); ax.invert_yaxis()
        ax.axvline(0, color=MUTED, lw=0.8); ax.set_xlabel("drop in held-out R² when the subgroup is shuffled")
        ax.set_title(f"Permutation importance, L1, GBT, {g} (blocked)"); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(L.V12, "g3_importance.png"), dpi=140, bbox_inches="tight"); plt.close(fig)


def main():
    B = jl("residual_budget.json")
    controls_plot()
    if B:
        budget_plot(B); region_plot(B)
    learning_plot(); importance_plot()
    print("plots written")


if __name__ == "__main__":
    main()
