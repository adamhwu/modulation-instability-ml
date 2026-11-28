"""v2 analysis: seed error bars, learning curve, DEL experiment, axis-fix comparison.

    MI_RES=results_v2 python src/analyze_v2.py
Uses val only, unless results_v2/test_results.json exists (written once by final_eval.py),
in which case test columns are added.
"""
import os, sys, json
import numpy as np
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
OLD = os.path.join(ROOT, "results")
COL = {"none": "#d55e00", "del": "#0072b2", "del1": "#56b4e9", "nonefix": "#e8a07a", "del1fix": "#a6cfe8", "phase": "#009e73", "l2": "#cc79a7",
       "B": "#0072b2", "ABC": "#009e73", "MLP": "#e69f00", "A": "#7f7f7f"}
LABEL = {"none": "no penalty", "del": "DEL λ=0.1", "del1": "DEL λ=1", "nonefix": "no penalty, γP0 frozen", "del1fix": "DEL λ=1, γP0 frozen", "phase": "all-pass filters", "l2": "L2 on filters"}


def fin(path):
    p = os.path.join(path, "final.json")
    return json.load(open(p)) if os.path.exists(p) else None


def runs(prefix, seeds=(0, 1, 2)):
    out = []
    for s in seeds:
        f = fin(os.path.join(RES, f"{prefix}_s{s}"))
        if f:
            f["_name"] = f"{prefix}_s{s}"
            out.append(f)
    return out


TEST = json.load(open(os.path.join(RES, "test_results.json"))) if os.path.exists(os.path.join(RES, "test_results.json")) else None


def ms(xs):
    xs = np.asarray(xs, float)
    if len(xs) == 0:
        return float("nan"), float("nan")
    return float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0


def row(label, rs, n_train):
    vs = [r["val_spec_rmse"] for r in rs]; vm = [r["val_map_rmse"] for r in rs]
    vt = [a + b for a, b in zip(vs, vm)]
    d = dict(model=label, n_train=n_train, n_seeds=len(rs), val_spec=ms(vs), val_map=ms(vm), val_sum=ms(vt))
    if TEST:
        ts = [TEST[r["_name"]]["test_spec_rmse"] for r in rs if r["_name"] in TEST]
        tm = [TEST[r["_name"]]["test_map_rmse"] for r in rs if r["_name"] in TEST]
        d.update(test_spec=ms(ts), test_map=ms(tm), test_sum=ms([a + b for a, b in zip(ts, tm)]))
    return d


def fmt(m):
    if np.isnan(m[0]):
        return "—"
    return f"{m[0]:.4f} ± {m[1]:.4f}" if m[1] > 0 else f"{m[0]:.4f}"


def table():
    rows = []
    a = fin(os.path.join(RES, "A_fix"))
    if a:
        a["_name"] = "A_fix"; rows.append(row("A (axis fixed)", [a], 300))
    for lab, pre, n in (("B (axis fixed)", "B", 300), ("A+B+C+DEL (axis fixed)", "ABC", 300),
                        ("MLP", "mlp", 300), ("MLP", "mlp_n3000", 2989)):
        rs = runs(pre)
        if rs:
            rows.append(row(lab, rs, n))
    lc = fin(os.path.join(RES, "LC_n3000"))
    if lc:
        lc["_name"] = "LC_n3000"
        rows.append(row(f"{lc['variant']} (axis fixed)", [lc], lc.get("train_n", 2989)))
    for c in ("none", "del", "del1", "phase", "l2", "nonefix", "del1fix"):
        rs = runs(f"C{c}")
        if rs:
            rows.append(row(f"C, {LABEL[c]}", rs, 300))
    cols = ["model", "n_train", "n_seeds", "val_spec", "val_map", "val_sum"] + (["test_spec", "test_map", "test_sum"] if TEST else [])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) if c in ("model", "n_train", "n_seeds") else fmt(r[c]) for c in cols) + " |")
    md = "\n".join(lines)
    open(os.path.join(RES, "metrics_v2.md"), "w", encoding="utf-8").write(
        "# v2 metrics (mean ± sample std over training seeds; RMSE on [0,1] scales)\n\n" + md + "\n")
    json.dump(rows, open(os.path.join(RES, "metrics_v2.json"), "w"), indent=1)
    print(md)
    return rows


def gn_stats(name):
    p = os.path.join(RES, name, "gradnorms.npy")
    f = fin(os.path.join(RES, name))
    if not os.path.exists(p) or f is None:          # finished runs only
        return None
    g = np.load(p)
    if g.ndim != 2 or len(g) == 0:
        return None
    tot = g[:, 1]; free = g[:, 2]
    ok = np.isfinite(tot)
    h = json.load(open(os.path.join(RES, name, "history.json")))
    lp = json.load(open(os.path.join(RES, name, "learned_params.json"))) if os.path.exists(os.path.join(RES, name, "learned_params.json")) else {}
    late = tot[ok][len(tot[ok]) // 2:]
    return dict(steps=int(len(g)), median=float(np.median(tot[ok])), p99=float(np.percentile(tot[ok], 99)),
                max=float(tot[ok].max()), frac_gt_1e3=float((tot[ok] > 1e3).mean()),
                late_median=float(np.median(late)), late_frac_gt_1e3=float((late > 1e3).mean()),
                nonfinite=int((~ok).sum()), free_median=float(np.median(free[ok])),
                best_val_sum=f["val_spec_rmse"] + f["val_map_rmse"],      # selected state, 1024 shots
                best_step=f["best_step"],
                last_val_sum=h[-1]["val_spec"] + h[-1]["val_map"],
                del_mon_last=h[-1]["del_mon"],
                net_gain_db_max=lp.get("free_net_gain_db_max"), net_gain_db_min=lp.get("free_net_gain_db_min"))


def pred_spread(name):
    """Case-to-case spread of the predicted val spectra (mean over pixels of std over cases)."""
    p = os.path.join(RES, name, "predictions.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return float(z["val_spec"].std(0).mean())


def del_experiment():
    out = {}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for c in ("none", "del", "del1", "phase", "l2", "nonefix", "del1fix"):
        for s in (0, 1, 2):
            name = f"C{c}_s{s}"
            st = gn_stats(name)
            if st is None:
                continue
            st["pred_spread"] = pred_spread(name)
            out[name] = st
            g = np.load(os.path.join(RES, name, "gradnorms.npy"))
            k = 50
            tot = np.nan_to_num(g[:, 1], nan=1e12)
            rm = np.array([np.median(tot[max(0, i - k):i + 1]) for i in range(len(tot))])
            ax[0].semilogy(g[:, 0], rm, c=COL[c], lw=1.2, alpha=0.85, label=LABEL[c] if s == 0 else None)
            h = json.load(open(os.path.join(RES, name, "history.json")))
            ax[1].plot([r["step"] for r in h], [r["val_spec"] + r["val_map"] for r in h], c=COL[c], lw=1.2,
                       alpha=0.85, label=LABEL[c] if s == 0 else None)
            ax[2].semilogy([r["step"] for r in h], [r["del_mon"] for r in h], c=COL[c], lw=1.2, alpha=0.85,
                           label=LABEL[c] if s == 0 else None)
    ax[0].set_title("Gradient norm before clipping (rolling median, 50 steps)")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("‖g‖")
    ax[1].set_title("Validation error (spectrum + map)"); ax[1].set_xlabel("step"); ax[1].set_ylabel("RMSE sum")
    ax[2].set_title("Full-band DEL residual (monitor)"); ax[2].set_xlabel("step")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(RES, "del_experiment.png"), dpi=110); plt.close()
    # condition summary
    summ = {}
    for c in ("none", "del", "del1", "phase", "l2", "nonefix", "del1fix"):
        xs = [v for k, v in out.items() if k.startswith(f"C{c}_")]
        if not xs:
            continue
        summ[c] = {key: ms([x[key] for x in xs if x.get(key) is not None])
                   for key in ("median", "p99", "max", "frac_gt_1e3", "late_median", "late_frac_gt_1e3",
                               "best_val_sum", "last_val_sum", "pred_spread", "del_mon_last", "net_gain_db_max")}
        summ[c]["n"] = len(xs)
    json.dump(dict(per_run=out, per_condition=summ), open(os.path.join(RES, "del_experiment.json"), "w"), indent=1)
    lines = ["| condition | runs | median ‖g‖ | 99th pct ‖g‖ | steps with ‖g‖>1e3 | best val sum | final val sum | pred. spread |",
             "|---|---|---|---|---|---|---|---|"]
    for c, d in summ.items():
        f = lambda m, p=2: (f"{m[0]:.{p}g} ± {m[1]:.{p}g}" if m[1] else f"{m[0]:.{p}g}")
        lines.append(f"| {LABEL[c]} | {d['n']} | {f(d['median'])} | {f(d['p99'])} | {d['frac_gt_1e3'][0]*100:.1f}% ± {d['frac_gt_1e3'][1]*100:.1f}% "
                     f"| {d['best_val_sum'][0]:.4f} ± {d['best_val_sum'][1]:.4f} | {d['last_val_sum'][0]:.4f} ± {d['last_val_sum'][1]:.4f} "
                     f"| {d['pred_spread'][0]:.3f} ± {d['pred_spread'][1]:.3f} |")
    md = "\n".join(lines)
    open(os.path.join(RES, "del_experiment.md"), "w", encoding="utf-8").write(md + "\n")
    print(md)
    return summ


def learning_curve():
    pts = {}
    for lab, pre, n in (("MLP", "mlp", 300), ("MLP", "mlp_n3000", 2989)):
        rs = runs(pre)
        if rs:
            pts.setdefault(lab, []).append((n, ms([r["val_spec_rmse"] for r in rs]), ms([r["val_map_rmse"] for r in rs])))
    lc = fin(os.path.join(RES, "LC_n3000"))
    v = lc["variant"] if lc else None
    if v:
        rs = runs(v)
        if rs:
            pts.setdefault(v, []).append((300, ms([r["val_spec_rmse"] for r in rs]), ms([r["val_map_rmse"] for r in rs])))
        pts[v].append((lc.get("train_n", 2989), (lc["val_spec_rmse"], 0.0), (lc["val_map_rmse"], 0.0)))
    # v1 MLP at 19,896 for context
    big = fin(os.path.join(OLD, "mlp_n20000"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, (key, title) in enumerate((("spec", "Spectrum"), ("map", "Correlation map"))):
        for lab, P in pts.items():
            P = sorted(P)
            x = [p[0] for p in P]; y = [p[1 + k][0] for p in P]; e = [p[1 + k][1] for p in P]
            ax[k].errorbar(x, y, yerr=e, marker="o", c=COL.get(lab, "k"), capsize=3, label=lab)
        if big:
            ax[k].scatter([big["n_train"]], [big[f"val_{key}_rmse"]], marker="s", c=COL["MLP"], alpha=0.5,
                          label="MLP (v1, 1 seed)")
        paper = 0.041 if key == "spec" else 0.081
        ax[k].axhline(paper, c="0.4", ls="--", lw=1)
        ax[k].text(320, paper + 0.001, "paper, ~57k cases (different val set)", fontsize=7, color="0.35")
        ax[k].set_xscale("log"); ax[k].set_xlabel("training cases"); ax[k].set_ylabel("val RMSE")
        ax[k].set_title(title); ax[k].spines[["top", "right"]].set_visible(False); ax[k].legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(RES, "learning_curve.png"), dpi=110); plt.close()
    json.dump({k: v for k, v in pts.items()}, open(os.path.join(RES, "learning_curve.json"), "w"), indent=1)
    return pts


def axis_effect():
    """v1 (free shift, no edge) vs v2 (fixed axis) for the same model families, val only."""
    out = {}
    for lab, old, new in (("A", "A", ["A_fix"]), ("B", "B", [f"B_s{s}" for s in range(3)]),
                          ("ABC", "ABC", [f"ABC_s{s}" for s in range(3)])):
        o = fin(os.path.join(OLD, old)); ns = [fin(os.path.join(RES, n)) for n in new]
        ns = [n for n in ns if n]
        if o and ns:
            out[lab] = dict(v1_val_spec=o["val_spec_rmse"], v1_val_map=o["val_map_rmse"],
                            v2_val_spec=ms([n["val_spec_rmse"] for n in ns]), v2_val_map=ms([n["val_map_rmse"] for n in ns]),
                            v2_spread=ms([pred_spread(n["name"]) for n in ns if pred_spread(n["name"]) is not None]))
    json.dump(out, open(os.path.join(RES, "axis_effect.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
    return out


def chaos_vs_gradients():
    """Scatter: perturbation growth of the trained network (end state, lyapunov.json 'NAME:last')
    vs median training gradient norm; Spearman rank correlation."""
    p = os.path.join(RES, "lyapunov.json")
    if not os.path.exists(p):
        return None
    L = json.load(open(p))
    pts = []
    for k, v in L.items():
        if not k.endswith(":last"):
            continue
        name = k[:-5]
        g = os.path.join(RES, name, "gradnorms.npy")
        if not os.path.exists(g) or fin(os.path.join(RES, name)) is None:
            continue
        gn = np.load(g)[:, 1]
        cond = name.split("_")[0]
        cond = cond[1:] if cond.startswith("C") else cond
        hh = json.load(open(os.path.join(RES, name, "history.json")))
        pts.append(dict(name=name, cond=cond, growth=v["log_growth_final"], med=float(np.nanmedian(gn)),
                        frac=float(np.mean(gn > 1e3)), fixed=v["grad_median"], gP0_end=hh[-1]["gP0"],
                        gP0_start=hh[0]["gP0"]))
    if len(pts) < 3:
        return None
    from scipy.stats import spearmanr
    x = [q["growth"] for q in pts]
    rho_med = spearmanr(x, [q["med"] for q in pts]).correlation
    rho_fix = spearmanr(x, [q["fixed"] for q in pts]).correlation
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    FAM = {"A": "#7f7f7f", "B": "#000000", "ABC": "#8c6d1f", "LC": "#8c6d1f"}
    def style(cond):
        return (FAM[cond], "s") if cond in FAM else (COL.get(cond, "#7f7f7f"), "o")
    for q in pts:
        c, mk = style(q["cond"])
        ax[0].scatter(q["growth"], q["med"], c=c, marker=mk, s=42, edgecolor="white", linewidth=0.8, zorder=3)
        ax[1].scatter(q["growth"], q["fixed"], c=c, marker=mk, s=42, edgecolor="white", linewidth=0.8, zorder=3)
    cq = [q for q in pts if q["cond"] not in FAM]
    rho_c = spearmanr([q["growth"] for q in cq], [q["med"] for q in cq]).correlation if len(cq) > 2 else float("nan")
    base = L.get("base")
    for a in ax:
        if base:
            a.axvline(base["log_growth_final"], c="0.5", ls="--", lw=1)
            a.text(base["log_growth_final"] + 0.1, a.get_ylim()[0] if False else 1.2, "physical\nfibre", fontsize=7, color="0.4")
        a.set_yscale("log"); a.set_xlabel("log perturbation growth through the trained network")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("median ‖g‖ during training")
    ax[0].set_title(f"Training gradients (ρ = {rho_med:.2f} all; {rho_c:.2f} C runs only)")
    ax[1].set_ylabel("median ‖g‖ at fixed parameters"); ax[1].set_title(f"Landscape roughness (Spearman ρ = {rho_fix:.2f})")
    from matplotlib.lines import Line2D
    seen = sorted({q["cond"] for q in pts})
    ax[1].legend([Line2D([], [], marker=style(s)[1], ls="", c=style(s)[0]) for s in seen],
                 [LABEL.get(s, s + " (axis fixed)") for s in seen], frameon=False, fontsize=8, loc="upper left")
    plt.tight_layout(); plt.savefig(os.path.join(RES, "chaos_vs_gradients.png"), dpi=110); plt.close()
    cq2 = [q for q in pts if q["cond"] not in FAM and "fix" not in q["cond"]]
    rho_g = spearmanr([q["gP0_end"] for q in cq2], [q["frac"] for q in cq2]).correlation if len(cq2) > 2 else float("nan")
    out = dict(points=pts, spearman_growth_vs_train_median=rho_med, spearman_growth_vs_fixed_param=rho_fix,
               spearman_gP0end_vs_frac_gt_1e3_C=rho_g,
               spearman_C_runs_only=rho_c, n_C=len(cq),
               n=len(pts), base_growth=base["log_growth_final"] if base else None)
    json.dump(out, open(os.path.join(RES, "chaos_vs_gradients.json"), "w"), indent=1)
    print(f"chaos vs gradients: n={len(pts)} spearman(train median)={rho_med:.2f} spearman(fixed)={rho_fix:.2f} "
          f"C-only (n={len(cq)}) {rho_c:.2f}; gP0_end vs frac>1e3 (C, n={len(cq2)}) {rho_g:.2f}")
    return out


if __name__ == "__main__":
    table()
    print()
    del_experiment()
    learning_curve()
    axis_effect()
    chaos_vs_gradients()
