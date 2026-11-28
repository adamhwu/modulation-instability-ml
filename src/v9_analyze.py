"""v9 analysis: results_v9/metrics_v9.md + .json, chain.png, final_overview.png.
Reads val data only; test / band numbers come from results_v9/final/results_final.json."""
import os, sys, json, glob, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v9_common as C9
from v9_common import V9, V7

INK, MUTED, BLUE, GREY, RED, ORANGE = "#1f2430", "#6b7280", "#3b6fb6", "#9aa3af", "#b4472f", "#c9772b"


def main():
    D = C.V5Data(); va = D.arrays("val_nb"); mean = D.train_mean("train")
    import v9_bridge_table  # noqa: F401  (rewrites bridge_val.json)
    bv = json.load(open(os.path.join(V9, "bridge_val.json"), encoding="utf-8"))
    ch = json.load(open(os.path.join(V9, "chain.json"), encoding="utf-8")) if os.path.exists(os.path.join(V9, "chain.json")) else None
    fp = os.path.join(V9, "final", "results_final.json")
    fin = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else None
    # ---- physics val table
    phys = {}
    for n in ["W_s0", "J_s0", "JS_s0"] + [f"S{k}_s0" for k in range(1, 6)] + ["V9F_s1", "V9F_s2", "T6K_s0"]:
        f = os.path.join(V7, "runs", n, "predictions.npz")
        if os.path.exists(f):
            z = np.load(f); m, _ = C9.metrics(z["val_spec"], z["val_map"], va, mean)
            fj = json.load(open(os.path.join(V7, "runs", n, "final.json"), encoding="utf-8"))
            m["opts"] = fj["args"].get("opts", []); m["best_step"] = fj["best_step"]; m["steps"] = fj["steps"]; m["learned"] = fj.get("learned", {})
            phys[n] = m
    md = ["# v9 metrics", "", "RMSE in the paper's units (maps as (r + 1)/2). 'aligned' = offset-aligned RMSE (per case the shift within ±1.5 px that best matches the predicted to the measured mean spectrum, applied to the predicted spectrum and map).",
          "Val = the 70 non-band val cases. Physics models: 1,024 shots.", ""]
    md += ["## Goal 1: bridge heads on a physics network (val)", "", "| configuration | heads | single head (mean): spec / map | ensemble: spec / map | ensemble aligned: spec / map | ensemble map skill | pattern |", "|---|---|---|---|---|---|---|"]
    for c, r in sorted(bv.items()):
        s, e = r["seed_mean"], r["ensemble"]
        md.append(f"| {c} | {len(r['heads'])} | {s['spec_rmse']:.4f} / {s['map_rmse']:.4f} | {e['spec_rmse']:.4f} / {e['map_rmse']:.4f} | {e['al_spec_rmse']:.4f} / {e['al_map_rmse']:.4f} | {e['map_skill']:+.3f} | {e['pattern_corr']:.3f} |")
    md.append("")
    if ch:
        md += ["## Goal 2: physics chain, carry-forward decisions (val, 1,024 shots)", "", "| stage | change | started from | val map skill: base → stage (gain) | val spec: base → stage | kept |", "|---|---|---|---|---|---|"]
        for r in ch["log"]:
            md.append(f"| {r['stage']} | {r['what']} | {r['base']} | {r['base_val']['map_skill']:+.4f} → {r['val']['map_skill']:+.4f} ({r['gain_map_skill']:+.4f}) | {r['base_val']['spec_rmse']:.4f} → {r['val']['spec_rmse']:.4f} | {'**yes**' if r['kept'] else 'no'} |")
        md += ["", f"Final physics configuration: base `{ch['base']}`, options {ch['opts']}, loss {ch['loss']}.", ""]
    if phys:
        md += ["## Physics models on val", "", "| run | options | spec raw / aligned | map raw / aligned | map skill | map VRMSE | valid | pattern | best step |", "|---|---|---|---|---|---|---|---|---|"]
        for n, m in phys.items():
            md.append(f"| {n} | {', '.join(m['opts']) or '-'} | {m['spec_rmse']:.4f} / {m['al_spec_rmse']:.4f} | {m['map_rmse']:.4f} / {m['al_map_rmse']:.4f} | {m['map_skill']:+.4f} | {m['map_vrmse']:.3f} | {m['map_valid_frac']:.2f} | {m['pattern_corr']:.3f} | {m['best_step']} / {m['steps']} |")
        md.append("")
    if fin:
        M, P = fin["models"], fin["paired"]
        md += [f"## FINAL: test (200) and band set (1,000), scored once ({fin['meta']['started']} – {fin['meta']['finished']})", "",
               "| model | test spec raw / aligned | test map raw [95% CI] / aligned | test map skill | band spec raw / aligned | band map raw [95% CI] / aligned | band map skill | VRMSE test / band | valid |", "|---|---|---|---|---|---|---|---|---|"]
        order = sorted(M, key=lambda t: (dict(reference=0, physics=1, llt=2, llt_ensemble=3, bridge_head=4, bridge_ensemble=5).get(M[t]["kind"], 9), t))
        for t in order:
            a, b = M[t]["test"], M[t]["band"]
            if "al_spec_rmse" in a:
                md.append(f"| {t} | {a['spec_rmse']:.4f} / {a['al_spec_rmse']:.4f} | {a['map_rmse']:.4f} [{a['ci95']['map_rmse'][0]:.4f}, {a['ci95']['map_rmse'][1]:.4f}] / {a['al_map_rmse']:.4f} | {a['map_skill']:+.3f} "
                          f"| {b['spec_rmse']:.4f} / {b['al_spec_rmse']:.4f} | {b['map_rmse']:.4f} [{b['ci95']['map_rmse'][0]:.4f}, {b['ci95']['map_rmse'][1]:.4f}] / {b['al_map_rmse']:.4f} | {b['map_skill']:+.3f} | {a['map_vrmse']:.3f} / {b['map_vrmse']:.3f} | {b['map_valid_frac']:.2f} |")
            else:
                md.append(f"| {t} (v6 scoring, 3-seed mean) | {a['spec_rmse']:.4f} / - | {a['map_rmse']:.4f} [{a['ci95']['map_rmse'][0]:.4f}, {a['ci95']['map_rmse'][1]:.4f}] / - | {a['map_skill']:+.3f} | {b['spec_rmse']:.4f} / - | {b['map_rmse']:.4f} [{b['ci95']['map_rmse'][0]:.4f}, {b['ci95']['map_rmse'][1]:.4f}] / - | {b['map_skill']:+.3f} | - | - |")
        for rn, lab in (("v6_bridge", "the v6 bridge (3-seed mean)"), ("v5_llt", "the v5 LLᵀ (3-seed mean)"), ("J_s0", "J_s0 (v8 physics + trace shift)")):
            rows = [t for t in order if f"{t}_minus_{rn}_test" in P and M[t]["kind"] in ("physics", "bridge_ensemble", "llt_ensemble")]
            if not rows:
                continue
            md += ["", f"### Paired differences vs {lab} (raw RMSE; bootstrap 95% interval over cases; negative = better)", "", "| model | test spec | test map | band spec | band map |", "|---|---|---|---|---|"]
            for t in rows:
                c = [f"{P[f'{t}_minus_{rn}_{part}'][k]['diff']:+.4f} [{P[f'{t}_minus_{rn}_{part}'][k]['lo']:+.4f}, {P[f'{t}_minus_{rn}_{part}'][k]['hi']:+.4f}]" for part in ("test", "band") for k in ("spec", "map")]
                md.append(f"| {t} | " + " | ".join(c) + " |")
        md.append("")
        # ---- figure: final overview
        want = ["v6_bridge_ref", "v5_llt_s0", "v5_llt__ens", "P_s0", "W_s0", "J_s0", "S1_s0", "S1c_s0", "S2_s0", "S3_s0", "S5_s0", "L1_s0", "V9F_s1", "V9F_s2", "T6K_s0"]
        keep = [t for t in want if t in M] + [t for t in order if M[t]["kind"] == "bridge_ensemble"]
        fig, axs = plt.subplots(1, 2, figsize=(13, 0.4 * len(keep) + 1.8), sharey=True)
        y = np.arange(len(keep))[::-1]
        col = lambda t: dict(reference=RED, physics=BLUE, bridge_ensemble=ORANGE, llt_ensemble=GREY, llt=GREY).get(M[t]["kind"], GREY)
        for ax, part, ttl in ((axs[0], "test", "test set (200 cases)"), (axs[1], "band", "band set (1,000 cases, seeds outside the training range)")):
            v = [M[t][part]["map_rmse"] for t in keep]; lo = [M[t][part]["ci95"]["map_rmse"][0] for t in keep]; hi = [M[t][part]["ci95"]["map_rmse"][1] for t in keep]
            for yi, vi, l_, h_, t in zip(y, v, lo, hi, keep):                    # dots with intervals: the axis does not start at zero
                ax.plot([l_, h_], [yi, yi], color=col(t), lw=2.2, solid_capstyle='round'); ax.plot([vi], [yi], 'o', ms=6.5, color=col(t), mec='white', mew=1.2)
            for yi, vi, hi_ in zip(y, v, hi):
                ax.text(hi_ + 0.0006, yi, f"{vi:.4f}", va="center", fontsize=8, color=INK)
            ax.set_xlim(0.07, max(hi) * 1.06); ax.set_title("map RMSE, " + ttl, fontsize=9.5, loc="left", color=INK); ax.set_xlabel("map RMSE (lower is better); bars: 95% interval", fontsize=8)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            ax.tick_params(labelsize=8, colors=MUTED); ax.grid(axis="x", color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
        axs[0].set_yticks(y); axs[0].set_yticklabels(keep, fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(V9, "final_overview.png"), dpi=150); plt.close(fig)
    if ch and ch["log"]:
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
        L = ch["log"]; x = np.arange(len(L))
        for ax, key, ttl in ((axs[0], "map_skill", "val map skill"), (axs[1], "spec_rmse", "val spectrum RMSE")):
            ax.plot(x, [r["base_val"][key] for r in L], color=GREY, lw=1.5, marker="o", ms=4, label="kept state the stage started from")
            ax.scatter(x, [r["val"][key] for r in L], s=46, color=[BLUE if r["kept"] else "white" for r in L], edgecolor=BLUE, linewidth=1.5, zorder=3, label="stage (filled = kept)")
            ax.set_xticks(x); ax.set_xticklabels([r["stage"] for r in L], fontsize=8); ax.set_title(ttl, fontsize=9.5, loc="left", color=INK)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            ax.tick_params(labelsize=8, colors=MUTED); ax.grid(color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
        axs[0].legend(fontsize=7.5, frameon=False)
        fig.suptitle("Physics chain: each stage against the last kept state (70 val cases, 1,024 shots)", fontsize=10, x=0.01, ha="left", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(V9, "chain.png"), dpi=150); plt.close(fig)
    open(os.path.join(V9, "metrics_v9.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    C.jdump(dict(bridge_val=bv, chain=ch, physics_val=phys, final=fin), os.path.join(V9, "metrics_v9.json"))
    print("analysis written:", len(bv), "bridge configs,", len(phys), "physics runs,", "final" if fin else "no final yet", flush=True)


if __name__ == "__main__":
    main()
