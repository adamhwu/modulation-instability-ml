"""v13 report: tables (markdown) and the overview figure from results_final.json (+ s5/s5_final.json).

    python src/v13_report.py [final_dir]          (CPU; no labels read)
Writes <final_dir>/tables.md and <final_dir>/overview.png.
"""
import os, sys, json, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V

TASKS = dict(T1="Seeds → spectrum", T2="Seeds → map", T3="Spectrum → map", T4="Map → spectrum",
             T5="Map → seed wavelengths", T6="Map → seed phase")
DESC = dict(BR="v9 bridge (16 heads)", BRk="bridge + k-NN residual head", L1="physics L1 alone",
            H3c="LLᵀ head, spectrum only", H3b="bridge + measured spectrum", H4c="MLP head, map only",
            H4b="bridge + measured map", H56c="MLP head, map only", LIB="physics library (search)",
            RB="rebuild, 40k (3-seed ensemble)", RB3k="rebuild, 2,989 cases (ensemble)", RBP="rebuild, abs. phases (ensemble)",
            RB_mean="rebuild, 40k (single-network mean)")
KIND = dict(BR="ours", BRk="ours", L1="ours", H3c="ours", H4c="ours", H56c="ours", LIB="ours",
            H3b="extra", H4b="extra", RB="rebuild", RB3k="rebuild", RBP="rebuild")
COL = dict(ours="#257de0", extra="#f47230", rebuild="#00b894", ref="#9c9c9c")   # palette slots 1-3 (all-pairs safe) + neutral
KIND_LABEL = dict(ours="ours, paper's input", extra="ours, more input than the paper", rebuild="paper's network, rebuilt",
                  ref="reference: bridge from seeds (not the task's input)")


def kind(t, m):
    return "ref" if (m == "BR" and t in ("T3", "T4")) else KIND.get(m, "ours")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def fmt(v, c=None, pct=True):
    return "–" if v is None else (f"{100 * v:.2f}%" if pct else f"{v:.4f}")


def phys(task, r):
    if task == "T5" and "PM" in r:
        return f"{r['PM']:.0f} pm RMS"
    if task == "T6" and "DEG" in r:
        return f"{r['DEG']:.1f}° RMS"
    return ""


SCALE = dict(T6=0.5)      # phase compared as error / 360 deg (ASSUMPTIONS 196b); stored values are error / 180 deg


def calib(R, phase_div=360):
    """Rebuild single-network mean on P3k vs the paper, per convention; phase / 360 deg or / 180 deg."""
    res, paper = R["results"], R["meta"]["paper"]; out = {}
    for c in V.CONV:
        rows = {}
        for t in TASKS:
            v = single_mean(res.get(t, {}), "P3k", c)
            if v is not None:
                v = 100 * v * (0.5 if (t == "T6" and phase_div == 360) else 1.0); rows[t] = (v, paper[t][0])
        out[c] = dict(rows=rows, mal=float(np.mean([abs(math.log(a / b)) for a, b in rows.values()])) if rows else None)
    return out


def single_mean(res_t, part, c, prefix="RB_s"):
    v = [m[part][c] for k, m in res_t.items() if k.startswith(prefix) and part in m and c in m[part]]
    return float(np.mean(v)) if v else None


def tables(R, S5, conv):
    res, meta = R["results"], R["meta"]
    L = [f"# v13 tables (convention for comparison with the paper: **{conv}**)", ""]
    c360, c180 = calib(R, 360), calib(R, 180)
    L += ["## Calibration: rebuild (single-network mean, P3k) vs the paper, 2-seed", "",
          "| task | paper | " + " | ".join(V.CONV) + " |", "|---|---|" + "---|" * len(V.CONV)]
    for t in TASKS:
        for cc, lab in ((c360, " (/360°)" if t == "T6" else ""), (c180, " (/180°)")) if t == "T6" else ((c360, ""),):
            row = [cc[c]["rows"].get(t, (None,))[0] for c in V.CONV]
            L.append(f"| {TASKS[t]}{lab} | {R['meta']['paper'][t][0]}% | " + " | ".join("–" if x is None else f"{x:.2f}%" for x in row) + " |")
    for cc, lab in ((c360, "phase /360°"), (c180, "phase /180°")):
        L.append(f"| mean abs. log ratio, {lab} |  | " + " | ".join("–" if cc[c]["mal"] is None else f"{cc[c]['mal']:.3f}" for c in V.CONV) + " |")
    L += ["", f"Best convention: **{conv}** (phase compared as error / 360°; ASSUMPTIONS 196b). "
          "Task 6 values below are error / 360°; under / 180° (the SI's degree column) they double.", ""]
    for t in TASKS:
        if t not in res:
            continue
        L += [f"## Task {t[1]}: {TASKS[t]} (paper {meta['paper'][t][0]}% 2-seed / {meta['paper'][t][1]}% 4-seed)", "",
              f"| model | test {conv} [95% CI] | band {conv} [95% CI] | P3k {conv} [95% CI] | P3k C0 | P3k physical | P3k − RB ({conv}, % points) [95% CI] |",
              "|---|---|---|---|---|---|---|"]
        models = [m for m in res[t] if "_s" not in m]
        for m in models + ["RB_mean"]:
            cells = []
            f = SCALE.get(t, 1.0)
            for p in ("test", "band", "P3k"):
                if m == "RB_mean":
                    v = single_mean(res[t], p, conv); cells.append(fmt(None if v is None else v * f)); continue
                r = res[t][m].get(p)
                cells.append("–" if r is None else f"{fmt(f * r[conv])} [{fmt(f * r['ci95'][conv][0])}, {fmt(f * r['ci95'][conv][1])}]")
            r3 = res[t].get(m, {}).get("P3k", {})
            c0 = "–" if not r3 else fmt(r3["C0"], pct=False)
            pr = R["paired"].get(f"{t}|{m}-RB|P3k", {}).get(conv)
            pd = "–" if pr is None else f"{100 * f * pr['diff']:+.2f} [{100 * f * pr['lo']:+.2f}, {100 * f * pr['hi']:+.2f}]"
            L.append(f"| {m}: {DESC.get(m, m)} | " + " | ".join(cells) + f" | {c0} | {phys(t, r3) if r3 else ''} | {pd} |")
        L.append("")
    if S5:
        L += ["## S5: 4-seed experiment (rebuild only, P3k4, single-network mean; ensemble where >1 network)", "",
              "| task | paper 4-seed | " + " | ".join(V.CONV) + " | networks | ensemble C1 | physical (C1) |", "|---|---|" + "---|" * 7]
        for t in TASKS:
            ks = [k for k in S5["models"] if k.startswith(t + "|") and S5["models"][k]["single_seed"]]
            ke = [k for k in S5["models"] if k.startswith(t + "|") and not S5["models"][k]["single_seed"]]
            if not ks:
                L.append(f"| {TASKS[t]} | {S5['paper_4seed'][t]}% | – | – | – | – | 0 (dropped for time) | – | – |"); continue
            for f, lab in (((0.5, " (/360°)"), (1.0, " (/180°)")) if t == "T6" else ((1.0, ""),)):
                vals = {c: f * 100 * np.mean([S5["models"][k]["summary"][c] for k in ks]) for c in V.CONV}
                ens = f"{f * 100 * S5['models'][ke[0]]['summary']['C1']:.2f}%" if ke else "–"
                c1 = vals["C1"] / 100 / f
                ph = f"{c1 * 5000:.0f} pm" if t == "T5" else (f"{c1 * 180:.1f}°" if t == "T6" else "")
                L.append(f"| {TASKS[t]}{lab} | {S5['paper_4seed'][t]}% | " + " | ".join(f"{vals[c]:.2f}%" for c in V.CONV) + f" | {len(ks)} | {ens} | {ph} |")
        m360 = {c: float(np.mean([abs(math.log(e["ours_pct"] * (0.5 if t == "T6" else 1.0) / e["paper_pct"])) for t, e in v["per_task"].items()]))
                for c, v in S5["calibration"].items() if v["per_task"]}
        L += ["", "S5 calibration, mean |log ratio|, phase / 360°: " + ", ".join(f"{c} {x:.3f}" for c, x in m360.items())
              + "; phase / 180°: " + ", ".join(f"{c} {v['mean_abs_log']:.3f}" for c, v in S5["calibration"].items() if v["mean_abs_log"] is not None), ""]
    L += [f"Failed parts: {meta['failed'] or 'none'}. Cases: {meta['n']}.", ""]
    return "\n".join(L)


def figure(R, conv, path, part="P3k"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res, paper = R["results"], R["meta"]["paper"]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), facecolor="white")
    for ax, t in zip(axs.ravel(), TASKS):
        ax.set_facecolor("white")
        ms = [m for m in res.get(t, {}) if "_s" not in m and part in res[t][m]]
        ms.sort(key=lambda m: res[t][m][part][conv], reverse=True)
        f = SCALE.get(t, 1.0)
        for i, m in enumerate(ms):
            r = res[t][m][part]; v = 100 * f * r[conv]; lo, hi = (100 * f * x for x in r["ci95"][conv])
            c = COL[kind(t, m)]
            ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([v], [i], s=46, color=c, edgecolor="white", linewidth=2, zorder=3)
            ax.text(hi, i, f" {v:.2f}%", va="center", ha="left", fontsize=8, color=INK2, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        pv = paper[t][0]
        ax.axvline(pv, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(pv, len(ms) - 0.2, f" paper {pv}%", fontsize=8, color=INK, va="bottom", ha="left")
        ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=9, color=INK)
        ax.set_ylim(-0.6, len(ms) + 0.4)
        xs = [100 * f * res[t][m][part]["ci95"][conv][1] for m in ms] + [pv]
        ax.set_xlim(0, max(xs) * 1.28)
        ax.set_title(f"{t[1]}. {TASKS[t]}", fontsize=10.5, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bbbbbb"); ax.tick_params(axis="x", colors=INK2, labelsize=8); ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"error, {conv} (%)" + (", phase error / 360°" if t == "T6" else ""), fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[k], marker="o", lw=2, markersize=6, markeredgecolor="white", label=KIND_LABEL[k]) for k in COL]
    h.append(Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 3)), label="paper, 2-seed (SI Table S3)"))
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Held-out P3k (n = {R['meta']['n'][part]}), {conv} convention, 95% bootstrap intervals", y=0.925, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=150); plt.close(fig)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(V.V13, "final")
    R = json.load(open(os.path.join(d, "results_final.json"), encoding="utf-8"))
    s5p = os.path.join(V.V13, "s5", "s5_final.json")
    S5 = json.load(open(s5p, encoding="utf-8")) if os.path.exists(s5p) else None
    cc = calib(R, 360); conv = min((c for c in V.CONV if cc[c]["mal"] is not None), key=lambda c: cc[c]["mal"])
    open(os.path.join(d, "tables.md"), "w", encoding="utf-8").write(tables(R, S5, conv))
    figure(R, conv, os.path.join(d, "overview.png"))
    print("report written to", d, "convention", conv)


if __name__ == "__main__":
    main()
