"""v6 analysis: results_v6/metrics_v6.md (+ .json) and figures.

    python src/v6_analyze.py           # CPU only
Reads results_v6/bridge/*/final.json, results_v6/runs/*/final.json, the v5 controls' val results and,
when present, results_v6/final/results_final.json.  Test labels are read only for example_maps_v6.png,
and only after the single final scoring exists.
"""
import os, sys, json, glob, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V6, V5 = os.path.join(ROOT, "results_v6"), os.path.join(ROOT, "results_v5")
FIN = os.path.join(V6, "final", "results_final.json")
OUT = os.environ.get("MI_ANALYZE_OUT", V6)
LAB = {"v5_llt": "LLᵀ reference (v5)", "v5_a": "(a) single route (v5)", "v5_b2": "(b2) three routes + gates (v5)",
       "H0__b2": "H0: (b2) spectrum + LLᵀ map, no training", "H0__a": "H0: (a) spectrum + LLᵀ map, no training", "H0__P": "H0: pooled-shots spectrum + LLᵀ map", "H0__PR": "H0: parareal spectrum + LLᵀ map", "H0__J2": "H0: J2 physics spectrum + LLᵀ map", "H0__S": "H0: single-network spectrum + LLᵀ map",
       "PR": "parareal: coarse predicts, fine fills in (gated)", "P": "pooled shots (b2 routes)", "S": "single network, three ways through",
       "T": "shared first 96 m", "J": "joint (b2) + LLᵀ head, end to end", "J__phys": "joint run, physics part alone", "J2": "joint, with the physics also fitting the data alone", "J2__phys": "joint (physics also fits alone), physics part alone",
       "PR__R1": "parareal output", "PR__R2": "parareal coarse sweep alone"}
VAR = {"llt_seeds": "LLᵀ map (seeds), physics spectrum + residual", "sum_seeds": "physics map + LLᵀ (seeds)",
       "llt_both": "LLᵀ map (seeds + physics features)", "sum_both": "physics map + LLᵀ (seeds + physics features)",
       "llt_phys": "LLᵀ map from physics features only", "sum_phys": "physics map + LLᵀ (physics features only)",
       "llt_both8": "LLᵀ map (seeds + 8 physics components)", "sum_both8": "physics map + LLᵀ (seeds + 8 physics components)",
       "llt_phys8": "LLᵀ map from 8 physics components only", "sumR_seeds": "each route's map + LLᵀ (seeds)"}


def lab(a):
    if "__" in a and a.split("__")[0] in VAR:
        v, fam = a.split("__")
        return f"bridge on {fam}: {VAR[v]}"
    return LAB.get(a, a)


def arm_of(name):
    return name.rsplit("_s", 1)[0] if "__" not in name else name.split("__")[0] + "__" + name.split("__")[1].rsplit("_s", 1)[0]


def ms(v, f="{:.4f}"):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "—"
    return f.format(np.mean(v)) + ("" if len(v) == 1 else " ± " + f.format(np.std(v, ddof=1)))


def load():
    br, runs = {}, {}
    for f in sorted(glob.glob(os.path.join(V6, "bridge", "*", "final.json"))):
        n = os.path.basename(os.path.dirname(f))
        if not n.endswith("_smoke"):
            br[n] = json.load(open(f, encoding="utf-8"))
    for f in sorted(glob.glob(os.path.join(V6, "runs", "*", "final.json"))):
        n = os.path.basename(os.path.dirname(f))
        if not n.startswith(("smoke", "pilot")):
            runs[n] = json.load(open(f, encoding="utf-8"))
    v5 = {}
    for n in ("a_s0", "a_s1", "a_s2", "b2_s0", "b2_s1", "b2_s2"):
        p = os.path.join(V5, "runs", n, "final.json")
        if os.path.exists(p):
            v5[n] = json.load(open(p, encoding="utf-8"))
    for n in ("llt_s0", "llt_s1", "llt_s2"):
        p = os.path.join(V5, "ref", n, "final.json")
        if os.path.exists(p):
            v5[n] = json.load(open(p, encoding="utf-8"))
    fin = json.load(open(FIN, encoding="utf-8")) if os.path.exists(FIN) else None
    return br, runs, v5, fin


def group(d):
    g = {}
    for n in d:
        g.setdefault(arm_of(n), []).append(n)
    return g


def tables(br, runs, v5, fin):
    L = ["# v6 metrics", "", "Spectrum / map RMSE in the paper's units. Skill against the 2,989-case train mean. \"±\" = spread across seeds; "
         "[..] = bootstrap 95% interval over cases of the seed-averaged error (does not include seed-to-seed variation).", ""]
    L += ["## Selection set: 70 non-band val cases", "", "| model | seeds | spectrum | map | map skill | best step |", "|---|---|---|---|---|---|"]
    for a, ns in group(v5).items():
        L.append(f"| {lab('v5_' + a)} | {len(ns)} | {ms([v5[n]['val_nb']['spec_rmse'] for n in ns])} | {ms([v5[n]['val_nb']['map_rmse'] for n in ns])} | "
                 f"{ms([v5[n]['val_nb']['map_skill'] for n in ns], '{:+.3f}')} | {', '.join(str(v5[n]['best_step']) for n in ns)} |")
    for a, ns in group(br).items():
        L.append(f"| {lab(a)} | {len(ns)} | {ms([br[n]['val_nb']['spec_rmse'] for n in ns])} | {ms([br[n]['val_nb']['map_rmse'] for n in ns])} | "
                 f"{ms([br[n]['val_nb']['map_skill'] for n in ns], '{:+.3f}')} | {', '.join(str(br[n]['best_step']) for n in ns)} |")
    for a, ns in group(runs).items():
        L.append(f"| {lab(a)} | {len(ns)} | {ms([runs[n]['val_nb']['spec_rmse'] for n in ns])} | {ms([runs[n]['val_nb']['map_rmse'] for n in ns])} | "
                 f"{ms([runs[n]['val_nb']['map_skill'] for n in ns], '{:+.3f}')} | {', '.join(str(runs[n]['best_step']) for n in ns)} |")
        if any("val_nb_physics_alone" in runs[n] for n in ns):
            q = [runs[n]["val_nb_physics_alone"] for n in ns if "val_nb_physics_alone" in runs[n]]
            L.append(f"| {lab(a + '__phys')} | {len(q)} | {ms([x['spec_rmse'] for x in q])} | {ms([x['map_rmse'] for x in q])} | {ms([x['map_skill'] for x in q], '{:+.3f}')} | — |")
    sb = {a: ns for a, ns in group(br).items() if a.startswith("sum_")}
    if sb:
        L += ["", "## Weight of the physics correlation matrix in the 'sum' bridges (mean a over pixels and val cases; start 0.5)", "", "| bridge | a |", "|---|---|"]
        for a, ns in sb.items():
            L.append(f"| {lab(a)} | {ms([br[n].get('a_mean_val') for n in ns], '{:.3f}')} |")
    L += ["", "## Training behaviour of the v6 physics arms", "",
          "| arm | seeds | grad median | steps > 1e3 | chaos | s / step | GB | min |", "|---|---|---|---|---|---|---|---|"]
    for a, ns in group(runs).items():
        f = [runs[n] for n in ns]
        L.append(f"| {lab(a)} | {len(ns)} | {ms([x['grad']['median'] for x in f], '{:.1f}')} | {100 * np.mean([x['grad']['frac_gt_1e3'] for x in f]):.2f}% | "
                 f"{ms([x.get('chaos', {}).get('out') for x in f], '{:.2f}')} | {np.mean([x['sec_per_step'] for x in f]):.2f} | {np.max([x['peak_mem_gb'] or 0 for x in f]):.1f} | {np.mean([x['minutes'] for x in f]):.0f} |")
    if fin:
        A = fin["arms"]
        order = [a for a in ["v5_llt", "v5_a", "v5_b2", "H0__b2", "H0__a", "H0__P", "H0__PR", "H0__J2", "H0__S"] if a in A] + sorted(a for a in A if "__" in a and a.split("__")[0] in VAR) + \
                [a for a in ["PR", "P", "S", "T", "J", "J__phys", "J2", "J2__phys"] if a in A]
        for part, title in (("test", f"Standard test set ({fin['meta']['n_test']} cases)"), ("band", f"Band set ({fin['meta']['n_band']} cases, never trained on)")):
            L += ["", f"## {title}", "", "| model | seeds | spectrum | map | map skill | valid |", "|---|---|---|---|---|---|"]
            for a in order:
                x = A[a][part]; ci = x["ci95_seedmean"]; sd = x["seed_sd"]
                f_ = lambda k: f"{x[k]:.4f}" + (f" ± {sd[k]:.4f}" if sd.get(k) is not None else "") + f" [{ci[k][0]:.4f}, {ci[k][1]:.4f}]"
                L.append(f"| {lab(a)} | {A[a]['n_seeds']} | {f_('spec_rmse')} | {f_('map_rmse')} | {x['map_skill']:+.3f} | {x['map_valid_frac']:.2f} |")
        L += ["", "## Paired differences against the v5 LLᵀ reference and H0 (negative = better)", "",
              "| model | vs | set | Δ spectrum [95%] | Δ map [95%] |", "|---|---|---|---|---|"]
        for a in order:
            for base in ("v5_llt", "H0__b2", "v5_b2"):
                for part in ("test", "band"):
                    k = f"{a}_minus_{base}_{part}"
                    if k in fin["paired"]:
                        d = fin["paired"][k]
                        L.append(f"| {lab(a)} | {lab(base)} | {part} | {d['spec']['diff']:+.4f} [{d['spec']['lo']:+.4f}, {d['spec']['hi']:+.4f}] | "
                                 f"{d['map']['diff']:+.4f} [{d['map']['lo']:+.4f}, {d['map']['hi']:+.4f}] |")
        rt = [a for a in A if "__R" in a]
        if rt:
            L += ["", "## Route outputs inside the multi-route runs", "", "| arm/route | test spectrum / map | band spectrum / map |", "|---|---|---|"]
            for a in sorted(rt):
                L.append(f"| {a} | {A[a]['test']['spec_rmse']:.4f} / {A[a]['test']['map_rmse']:.4f} | {A[a]['band']['spec_rmse']:.4f} / {A[a]['band']['map_rmse']:.4f} |")
    pr = [n for n in runs if arm_of(n) == "PR"]
    if pr:
        L += ["", "## Parareal: learned fine-correction gate and one-segment surprise along the fibre (seed means)", "",
              "| sync z (m) | " + " | ".join(f"{19.25 * (s + 1):.0f}" for s in range(20)) + " |", "|---|" + "---|" * 20]
        g = np.mean([runs[n]["describe"]["pr_gate"] for n in pr if "describe" in runs[n]], 0)
        c = np.mean([np.asarray(runs[n]["cons_vs_z"])[:, 0] for n in pr if "cons_vs_z" in runs[n]], 0)
        L.append("| gate g | " + " | ".join(f"{x:.2f}" for x in g) + " |")
        L.append("| surprise | " + " | ".join(f"{x:.3f}" for x in c) + " |")
    pp = [n for n in runs if arm_of(n) == "P"]
    if pp:
        L += ["", "## Pooled shots: learned route weights", "", "| seed | R1 | R2 | R3 |", "|---|---|---|---|"]
        for n in pp:
            w = runs[n].get("describe", {}).get("pool_weights")
            if w:
                L.append(f"| {n} | " + " | ".join(f"{x:.3f}" for x in w) + " |")
    open(os.path.join(OUT, "metrics_v6.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def figs(br, runs, v5, fin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 9, "legend.frameon": False})
    pr = [n for n in runs if arm_of(n) == "PR"]
    if pr:
        z = [19.25 * (s + 1) for s in range(20)]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        pal = ["#3a6ea5", "#c76b29", "#7a9a3a"]
        for i, n in enumerate(pr):
            if "describe" in runs[n]:
                ax[0].plot(z, runs[n]["describe"]["pr_gate"], "o-", color=pal[i % 3], lw=1.8, ms=3, label=f"seed {n[-1]}")
            if "cons_vs_z" in runs[n]:
                ax[1].semilogy(z, np.asarray(runs[n]["cons_vs_z"])[:, 0], "o-", color=pal[i % 3], lw=1.8, ms=3, label=f"seed {n[-1]}")
        ax[0].axhline(0.88, color="#999", ls=":", lw=1); ax[0].set_ylim(0, 1); ax[0].set_xlabel("end of segment z (m)"); ax[0].set_ylabel("fine-correction gate g")
        ax[0].set_title("Fine-correction gate per 19 m segment (start 0.88)", fontsize=10)
        for a_ in ax:
            a_.axvline(130, color="#999", ls="--", lw=0.8)
        ax[1].set_xlabel("end of segment z (m)"); ax[1].set_ylabel("one-segment surprise\n|F − G|² / power, MI band")
        ax[1].set_title("Fine vs coarse over one segment from the same start", fontsize=10); ax[0].legend(fontsize=8)
        fig.suptitle("Parareal network: where it uses the fine route (dashed: learned branch starts)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "parareal_gates.png"), dpi=130); plt.close(fig)
    if fin:
        A = fin["arms"]
        rows = [a for a in ["v5_llt", "H0__b2", "H0__P", "sum_seeds__P", "sum_seeds__b2", "sumR_seeds__b2", "llt_phys8__b2", "sum_both8__b2", "J", "J2"] if a in A] + \
               [a for a in ["v5_b2", "v5_a", "P", "PR", "S", "T"] if a in A]
        fig, ax = plt.subplots(1, 2, figsize=(11, 0.42 * len(rows) + 1.4), sharey=True)
        y = np.arange(len(rows))[::-1]
        for j, key in enumerate(("spec_rmse", "map_rmse")):
            for part, c, off in (("test", "#3a6ea5", 0.17), ("band", "#c76b29", -0.17)):
                v = [A[a][part][key] for a in rows]
                lo = [A[a][part]["ci95_seedmean"][key][0] for a in rows]; hi = [A[a][part]["ci95_seedmean"][key][1] for a in rows]
                ax[j].errorbar(v, y + off, xerr=[np.array(v) - lo, np.array(hi) - v], fmt="o", color=c, ms=4, lw=1, label=f"{part} set" if j == 0 else None)
            ax[j].set_xlabel(("spectrum" if j == 0 else "map") + " RMSE"); ax[j].xaxis.set_major_locator(plt.MaxNLocator(5))
            for a_ in ("v5_llt",):
                if a_ in A:
                    ax[j].axvline(A[a_]["band"][key], color="#c76b29", ls=":", lw=1); ax[j].axvline(A[a_]["test"][key], color="#3a6ea5", ls=":", lw=1)
        ax[0].set_yticks(y); ax[0].set_yticklabels([lab(a) for a in rows], fontsize=8); ax[0].legend(fontsize=8, loc="lower right")
        fig.suptitle("v6: test and band-set errors (dots: seed mean; bars: 95% case bootstrap; dotted: LLᵀ reference)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "bridge_results.png"), dpi=130); plt.close(fig)
        example_maps(fin, plt)


def example_maps(fin, plt):
    os.environ["MI_TEST_UNLOCK"] = "1"                       # after the single final scoring: only to draw 4 test cases
    import v5_common as C
    D = C.V5Data()
    te = D.arrays("test")
    A = fin["arms"]
    best = "sum_seeds__P" if "sum_seeds__P" in A else None
    cols = [("data", None, None), ("LLᵀ reference (v5)", os.path.join(V5, "final", "test_pred_llt_s0.npz"), None),
            ("(b2) physics (v5)", os.path.join(V5, "final", "test_pred_b2_s0.npz"), None)]
    if "P" in A:
        cols.append(("pooled shots", os.path.join(V6, "final", "test_pred_P_s0.npz"), None))
    if best:
        cols.append(("bridge on pooled shots\n(physics map + LLᵀ)", os.path.join(V6, "final", f"test_pred_{best.split('__')[0]}__{best.split('__')[1]}_s0.npz"), best))
    cols = [c for c in cols if c[1] is None or os.path.exists(c[1])]
    isb = D.is_band[te["idx"]]
    rng = np.random.default_rng(3)
    cases = list(rng.choice(np.nonzero(~isb)[0], 2, replace=False)) + list(rng.choice(np.nonzero(isb)[0], 2, replace=False))
    P = {c[1]: np.load(c[1])["map"].astype(np.float32) for c in cols if c[1]}
    fig, ax = plt.subplots(len(cases), len(cols), figsize=(2.9 * len(cols), 2.9 * len(cases)), squeeze=False)
    wl = D.ds.corr_wl + 0.8
    ext = [wl.min(), wl.max(), wl.min(), wl.max()]
    for i, c in enumerate(cases):
        for j, (ttl, path, _) in enumerate(cols):
            m = te["map"][c] if path is None else P[path][c]
            im = ax[i, j].imshow(2 * m - 1, vmin=-1, vmax=1, cmap="RdBu_r", origin="lower", extent=ext)
            ax[i, j].grid(False)
            sd = te["seeds"][c]
            t = (f"data, case {int(te['idx'][c])} ({'band' if isb[c] else 'non-band'})\nseeds {sd[0]:.2f}, {sd[1]:.2f} nm" if path is None
                 else f"{ttl}\nRMSE {np.sqrt(((m - te['map'][c]) ** 2).mean()):.3f}")
            ax[i, j].set_title(t, fontsize=8)
            if j:
                ax[i, j].set_yticklabels([])
            if i < len(cases) - 1:
                ax[i, j].set_xticklabels([])
    fig.colorbar(im, ax=ax, shrink=0.6, label="Pearson correlation")
    fig.suptitle("Correlation maps for 4 test cases (2 non-band, 2 band); axes: true wavelength (nm)", fontsize=10)
    fig.savefig(os.path.join(OUT, "example_maps_v6.png"), dpi=110, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    br, runs, v5, fin = load()
    tables(br, runs, v5, fin)
    figs(br, runs, v5, fin)
    print("analysis written:", len(br), "bridge nets,", len(runs), "physics runs, final:", bool(fin))
