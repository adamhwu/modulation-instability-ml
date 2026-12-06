"""v15 report: final.json -> final/tables.md, the 12-cell summary table (final/summary_table.md) and the plots
cells_vs_paper.png, budget_curves.png, example_maps.png (results_v15/).

    python src/v15_report.py [--dry]         (CPU)
"""
import os, sys, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v15_common as U
import v15_gap as G

FD = os.path.join(U.V15, "final")
TNAME = dict(T1="Seeds → spectrum", T2="Seeds → map", T3="Spectrum → map", T4="Map → spectrum", T5="Map → wavelengths", T6="Map → phase (÷360°)")
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white", "font.family": "DejaVu Sans"})


def pick(R, exp, cell, role, part):
    c = [r for r in R.values() if r["exp"] == exp and r["cell"] == cell and r["role"] == role and r["part"] == part]
    return min(c, key=lambda r: r["C1"]) if c else None


def summary_rows(F, dry):
    R, P = F["results"], F["paired"]; rows = []
    for exp in (2, 4):
        part = "val" if dry else ("P3k" if exp == 2 else "P3k4")
        for cell in U.CELLS:
            paper = U.PAPER[exp][cell]
            best = [r for r in R.values() if r["exp"] == exp and r["cell"] == cell and r["role"] == "best" and r["part"] == part]
            b = best[0] if best else None
            base = None if b is None else next((r for r in R.values() if r["exp"] == exp and r["cell"] == cell and r["role"] == "baseline" and r["part"] == part and r["budget"] == b["budget"]), None)
            pd = None
            if b and base:
                pd = P.get(f"{b['id']}|{cell}|{part} - {base['id']}")
            rows.append(dict(exp=exp, cell=cell, paper=paper, ours=b, base=base, paired=pd))
    return rows


def fmt_rows(rows, nets=None):
    nets = nets or {}
    L = ["| cell | paper (57k) | ours (held-out) | budget used | same-budget baseline | beats paper? | beats baseline? |", "|---|---|---|---|---|---|---|"]
    wins = 0
    for r in rows:
        nm = f"{r['exp']}-seed {r['cell'][1]} {TNAME[r['cell']]}"
        if r["ours"] is None:
            L.append(f"| {nm} | {r['paper']} | – | – | – | – | – |"); continue
        o, b, pd = r["ours"], r["base"], r["paired"]
        bp = o["C1"] < r["paper"]; ci_bp = o["ci"][1] < r["paper"]
        bb = pd is not None and pd["hi"] < 0
        win = bp and bb; wins += win
        L.append(f"| {nm} | {r['paper']} | {'**' if win else ''}{o['C1']:.2f}{'**' if win else ''} [{o['ci'][0]:.2f}, {o['ci'][1]:.2f}] | {o['budget']} ({U.BUDGET[o['budget']]:,}) | "
                 f"{'–' if b is None else format(b['C1'], '.2f') + ('' if nets.get(b['id'], 3) >= 3 else ' (' + str(nets[b['id']]) + ' net)')} | {'yes' if bp else 'no'}{'' if (not bp or ci_bp) else ' (interval reaches the paper)'} | "
                 f"{'–' if pd is None else ('yes' if bb else 'no') + f' ({pd['diff']:+.2f} [{pd['lo']:+.2f}, {pd['hi']:+.2f}])'} |")
    return L, wins


def tables(F, dry):
    R = F["results"]
    L = [f"# v15 final tables ({'DRY: VAL sets' if dry else 'held-out'}; scored {F['time']}; C1 %, 95% bootstrap intervals)", ""]
    if F["failed"]:
        L += [f"**Failed parts:** {F['failed']}", ""]
    for exp in (2, 4):
        for part in sorted({r["part"] for r in R.values() if r["exp"] == exp}, key=lambda p: p == "band"):
            L += [f"## {exp}-seed, {part}", "", "| cell | paper | model | role | budget | C1 % | 95% interval | n | notes |", "|---|---|---|---|---|---|---|---|---|"]
            for cell in U.CELLS:
                rr = sorted([r for r in R.values() if r["exp"] == exp and r["cell"] == cell and r["part"] == part], key=lambda r: (r["role"] != "best", r["role"] == "baseline", r["C1"]))
                for i, r in enumerate(rr):
                    note = (f"{r['PMabs']:.0f} pm" if "PMabs" in r else "") + (f"{r['DEGabs']:.1f}°" if "DEGabs" in r else "")
                    L.append(f"| {TNAME[cell] if i == 0 else ''} | {U.PAPER[exp][cell] if i == 0 else ''} | {r['id']} | {r['role']} | {r['budget']} | {r['C1']:.2f} | {r['ci'][0]:.2f}–{r['ci'][1]:.2f} | {r['n']} | {note} |")
            L.append("")
    L += ["## Paired differences (C1 points; model − same-budget baseline; 95% interval)", ""]
    for k, v in sorted(F["paired"].items()):
        L.append(f"- {k}: {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")
    return L


def plot_cells(rows, path, dry):
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    labs = []
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i; labs.append(f"{r['exp']}-seed  {TNAME[r['cell']]}")
        ax.plot([0.4, 2.1], [y, y], color=GRID, lw=1, zorder=0)
        if r["base"] is not None:
            ax.scatter([r["base"]["C1"] / r["paper"]], [y], s=64, color=ORANGE, zorder=3, edgecolor="white", linewidth=2)
        if r["ours"] is not None:
            x = r["ours"]["C1"] / r["paper"]
            ax.scatter([x], [y], s=64, color=BLUE, zorder=4, edgecolor="white", linewidth=2)
            ax.annotate(f"{r['ours']['C1']:.2f} vs {r['paper']}  ({r['ours']['budget']})", (2.14, y), va="center", fontsize=8.5, color=INK2, annotation_clip=False)
    ax.axvline(1.0, color=INK2, lw=1.2, ls="--", zorder=1)
    ax.text(1.02, len(rows) - 0.45, "paper (57k cases)", ha="left", va="bottom", fontsize=9, color=INK2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labs[::-1]); ax.set_xlim(0.4, 2.1); ax.set_ylim(-0.7, len(rows) + 0.1)
    ax.set_xlabel("error relative to the paper's number (C1 ÷ paper; left of the line = better than the paper)")
    ax.scatter([], [], s=64, color=BLUE, label="ours (best frozen model)"); ax.scatter([], [], s=64, color=ORANGE, label="same-budget baseline (paper network, absolute phases)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.11), ncol=2, frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.5)
    ax.set_title(f"v15: 12 cells vs the paper ({'VAL sets, dry run' if dry else 'held-out P3k / P3k4'})", loc="left", fontsize=11, color=INK, pad=14)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.27, right=0.80, top=0.92, bottom=0.17); fig.savefig(path, dpi=160); plt.close(fig)


def plot_budget(path):
    rows = G.collect()
    cells = []
    for exp in (2, 4):
        for c in U.CELLS:
            ours = [r for r in rows if r[0] == exp and r[1] == c and r[2] == "ours"]
            if len({r[5] for r in ours if r[5] > U.BUDGET["R6k"]}) >= 1:
                cells.append((exp, c))
    if not cells:
        return False
    n = len(cells); ncol = min(3, n); nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.2 * nrow), squeeze=False)
    for k, (exp, c) in enumerate(cells):
        ax = axs[k // ncol][k % ncol]; paper = U.PAPER[exp][c]
        for kind, col, lab in (("ours", BLUE, "ours (best per rung)"), ("baseline", ORANGE, "baseline")):
            pts = {}
            for r in rows:
                if r[0] == exp and r[1] == c and r[2] == kind:
                    pts[r[5]] = min(pts.get(r[5], 1e9), r[6])
            xs = sorted(pts)
            if xs:
                ax.plot(xs, [pts[x] for x in xs], color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=lab)
                ax.annotate(f"{pts[xs[-1]]:.2f}", (xs[-1], pts[xs[-1]]), textcoords="offset points", xytext=(6, 0), va="center", fontsize=8.5, color=INK2)
        ax.axhline(paper, color=INK2, lw=1.2, ls="--"); ax.text(2700, paper, f"paper {paper} (57k)", va="bottom", fontsize=8.5, color=INK2)
        ax.set_xscale("log"); ax.set_xticks([2989, 5978, 11956, 28500]); ax.set_xticklabels(["3k", "6k", "12k", "28.5k"]); ax.minorticks_off()
        ax.set_xlim(2500, 42000); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"{exp}-seed {TNAME[c]}", loc="left", fontsize=10)
        if k % ncol == 0:
            ax.set_ylabel(f"VAL1k C1 (%)")
        if k // ncol == nrow - 1:
            ax.set_xlabel("real training cases")
        if k == 0:
            ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for k in range(n, nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    fig.suptitle("v15 learning curves on VAL1k / VAL1k4 (selection sets): ours vs same-budget baseline vs the paper's line", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(path, dpi=160); plt.close(fig)
    return True


def plot_maps(path):
    p = os.path.join(FD, "example_maps.npz")
    if not os.path.exists(p):
        return False
    z = np.load(p); keys = [k for k in z.files if k.endswith("__T2") or k.endswith("__T3")]
    k2 = [k for k in keys if k.endswith("__T2") and "P4" not in k and "B4" not in k]; k3 = [k for k in keys if k.endswith("__T3") and not k.startswith("E4")]
    cols = [("measured", z["true_map_P3k"])] + ([("seeds → map (ours)", z[k2[0]])] if k2 else []) + ([("spectrum → map (ours)", z[k3[0]])] if k3 else [])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#d9d9d9", ORANGE])
    fig, axs = plt.subplots(4, len(cols), figsize=(2.9 * len(cols) + 0.8, 11.2), squeeze=False)
    sd = z["true_seeds_P3k"]
    for i in range(4):
        for j, (nm, M) in enumerate(cols):
            ax = axs[i][j]; im = ax.imshow(2 * np.asarray(M[i], dtype=np.float32) - 1, cmap=cmap, vmin=-1, vmax=1, origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(nm, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"case {i + 1}\nλ {min(sd[i][:2]):.2f}, {max(sd[i][:2]):.2f} nm", fontsize=8.5)
            if j > 0:
                e = 100 * float(np.sqrt(np.mean((np.asarray(M[i], dtype=np.float64) - np.asarray(cols[0][1][i], dtype=np.float64)) ** 2)))
                ax.set_xlabel(f"C1 {e:.1f}%", fontsize=8.5)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label("correlation ρ"); cb.outline.set_visible(False)
    fig.suptitle("Four P3k cases (2-seed): measured correlation map and the frozen models' predictions", x=0.02, ha="left", fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return True


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    F = json.load(open(os.path.join(FD, "final_dry.json" if a.dry else "final.json"), encoding="utf-8"))
    sfx = "_dry" if a.dry else ""
    open(os.path.join(FD, f"tables{sfx}.md"), "w", encoding="utf-8").write("\n".join(tables(F, a.dry)) + "\n")
    rows = summary_rows(F, a.dry)
    nets = {e['id']: len(e['spec'].get('names', [0, 0, 0])) for e in F['frozen']['entries'] if e['role'] == 'baseline'}
    L, wins = fmt_rows(rows, nets)
    open(os.path.join(FD, f"summary_table{sfx}.md"), "w", encoding="utf-8").write("\n".join(L) + f"\n\nWins (beats the paper AND the same-budget baseline): {wins} of 12\n")
    plot_cells(rows, os.path.join(U.V15, f"cells_vs_paper{sfx}.png"), a.dry)
    b = plot_budget(os.path.join(U.V15, f"budget_curves{sfx}.png"))
    m = False if a.dry else plot_maps(os.path.join(U.V15, "example_maps.png"))
    print("\n".join(L)); print(f"wins {wins}; budget plot {b}; maps plot {m}")


if __name__ == "__main__":
    main()
