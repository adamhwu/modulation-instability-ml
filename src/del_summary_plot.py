"""Compact DEL-experiment figure: one dot per run (seed), by condition."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
d = json.load(open(os.path.join(RES, "del_experiment.json")))["per_run"]
L = json.load(open(os.path.join(RES, "lyapunov.json")))
base = L["base"]["log_growth_final"]
order = [("none", "no\npenalty", "#d55e00"), ("l2", "L2 on\nfilters", "#cc79a7"),
         ("nonefix", "no pen.,\nγP0 fixed", "#e8a07a"),
         ("del", "DEL\nλ=0.1", "#0072b2"), ("del1", "DEL\nλ=1", "#56b4e9"),
         ("del1fix", "DEL λ=1,\nγP0 fixed", "#a6cfe8"),
         ("phase", "all-pass\nfilters", "#009e73")]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for i, (c, lab, col) in enumerate(order):
    runs = {k: v for k, v in d.items() if k.startswith(f"C{c}_s")}
    for k, v in runs.items():
        j = (int(k[-1]) - 1) * 0.12
        ax[0].scatter(i + j, 100 * v["frac_gt_1e3"], c=col, s=55, edgecolor="white", zorder=3)
        ax[1].scatter(i + j, L.get(k + ":last", {}).get("log_growth_final", np.nan), c=col, s=55, edgecolor="white", zorder=3)
        ax[2].scatter(i + j, v["best_val_sum"], c=col, s=55, edgecolor="white", zorder=3)
ax[1].axhline(base, c="0.5", ls="--", lw=1); ax[1].text(len(order) - 0.6, base + 0.15, "physical fibre", fontsize=8, color="0.4", ha="right")
ax[0].set_ylabel("% of steps with ‖g‖ > 1e3"); ax[0].set_title("Training instability (each dot = one seed)")
ax[1].set_ylabel("log perturbation growth (end state)"); ax[1].set_title("How chaotic the trained network is")
ax[2].set_ylabel("best val RMSE (spectrum + map)"); ax[2].set_title("Accuracy at 300 cases (lower is better)")
for a in ax:
    a.set_xticks(range(len(order))); a.set_xticklabels([o[1] for o in order], fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(RES, "del_summary.png"), dpi=110)
print("saved")
