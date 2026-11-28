"""v12: results_v12/residual_budget.md from residual_budget.json, r0_summary.json, r1_controls.json, the R2 / R4 unit
files and floor_v12.json.

    python src/v12_report.py
"""
import os, sys, json, glob, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L

MODELS = ("knn", "gbt", "mlp", "knn+gbt", "knn+mlp")
LAB = dict(L1="v9 physics L1", S3="v10 physics S3", LLT="v5 LLᵀ (3 seeds)", BR="v9 16-head bridge")
GL = dict(G1="G1 seeds", G2="G2 + index", G3="G3 + sequence", G4="G4 + previous residuals (online)", G5="G5 + own measurement (diagnostic)", G4w="G4w + residual windows (online, agent addition)")


def jl(n):
    p = os.path.join(L.V12, n)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def f4(x):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:+.3f}"


def main():
    B = jl("residual_budget.json"); R0 = jl("r0_summary.json"); FL = jl("floor_v12.json")
    UN = {}
    for f in glob.glob(os.path.join(L.OUT, "r2_*.json")):
        r = json.load(open(f, encoding="utf-8")); UN[(r["base"], r["model"], r["group"], r["scheme"])] = r
    out = ["# v12 residual budget", "",
           "All numbers are held-out on the 15,000-case residual pool (non-band cases that no base model saw). R² = 1 − SSE/SST, SST about the training-fold mean, pooled over the 5 folds; [min, max] over folds. Blocked = 5 contiguous blocks in acquisition order with a 200-case gap (the main scheme); random = random 5-fold.", ""]
    out += ["## Base models on the residual pool", "", "| base | spectrum rms | map rms | MC sampling rms spec / map | MC share spec / map | top-20 map PCs cover |", "|---|---|---|---|---|---|"]
    for b, r in (R0 or {}).items():
        out.append(f"| {LAB.get(b, b)} | {r['spec_rms']:.4f} | {r['map_rms']:.4f} | {r.get('mc_spec_rms', float('nan')):.4f} / {r.get('mc_map_rms', float('nan')):.4f} | "
                   f"{100 * r.get('mc_spec_share', 0):.1f}% / {100 * r.get('mc_map_share', 0):.1f}% | {100 * r['map_cover_20_L1basis']:.1f}% |")
    if FL:
        out += ["", f"Pair floors (usable non-band pool, 23,634 pairs within 0.06 nm / 0.4 rad, extrapolated to zero input distance, ÷√2): spectrum {FL['spec']['floor']:.4f} [{FL['spec']['ci95'][0]:.4f}, {FL['spec']['ci95'][1]:.4f}], map {FL['map']['floor']:.4f} [{FL['map']['ci95'][0]:.4f}, {FL['map']['ci95'][1]:.4f}]. "
                f"Repeats 0–10 cases apart: spectrum {np.mean(FL['spec']['by_separation']['floor'][:2]):.4f}, map {np.mean(FL['map']['by_separation']['floor'][:2]):.4f}.", ""]
    for tgt, tl in (("spec", "Spectrum"), ("map", "Map (off-diagonal)")):
        out += [f"## {tl} residual: held-out R² by base model, feature group, residual model", ""]
        for b in [x for x in ("L1", "S3", "LLT", "BR") if any(k[0] == x for k in UN)]:
            out += [f"**{LAB[b]}**", "", "| group | scheme | " + " | ".join(MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
            for g in ("G1", "G2", "G3", "G4", "G4w", "G5"):
                for sc in ("blocked", "random"):
                    cells = []
                    for m in MODELS:
                        r = UN.get((b, m, g, sc))
                        cells.append(f"{r[tgt]['r2']:+.3f} [{r[tgt]['r2_fold_min']:+.3f}, {r[tgt]['r2_fold_max']:+.3f}]" if r else "")
                    if any(cells):
                        out.append(f"| {g} | {sc} | " + " | ".join(cells) + " |")
            out.append("")
    if B:
        out += ["## Variance budget (blocked CV, best residual model per group, made monotone over the cumulative groups)", "",
                "Shares of the residual's mean square. Bias = constant mean residual. Sampling = the physics model's own Monte Carlo variance at 512 shots. Remainder RMS: what no feature set explained (data part, sampling noise removed), against the pair floors.", ""]
        for tgt, tl in (("spec", "Spectrum"), ("map", "Map")):
            out += [f"**{tl}**", "", "| base | rms | bias | G1 | G2 | G3 | G4 (online) | G5 (diagnostic) | sampling | remainder | remainder rms: seeds-only / online / with own measurement | floor seeds-only / repeats ≤ 10 apart | G4w extra (online) |",
                    "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for b, rb in B["bases"].items():
                r = rb[tgt]; s = r["schemes"]["blocked"]; inc = s["increments"]
                cell = lambda g: (f"{100 * inc[g]['share']:.1f}% ({inc[g]['best_model']})" if g in inc else "—")
                w = s.get("G4w")
                out.append(f"| {LAB.get(b, b)} | {r['rms']:.4f} | {100 * max(r['bias'], 0):.1f}% | {cell('G1')} | {cell('G2')} | {cell('G3')} | {cell('G4')} | {cell('G5')} | {100 * r['mc_share']:.1f}% | {100 * s['remainder']:.1f}% | "
                           f"{s['remainder_rms_seeds_only']:.4f} / {s['remainder_rms_online']:.4f} / {s['remainder_rms_with_diag']:.4f} | {B['floors'][tgt]['seeds_only']:.4f} / {B['floors'][tgt]['near_0_10']:.4f} | "
                           f"{(f'{100 * w['extra_share']:.1f}% ({w['best_model']}) → {w['remainder_rms_online_ext']:.4f}') if w else '—'} |")
            out.append("")
        if B.get("consistency"):
            out += ["## Consistency across base models (R5)", "", "Correlation of the held-out explained parts (best model, blocked), element-wise and of the per-case size.", "", "| pair | group | element-wise corr | per-case size corr |", "|---|---|---|---|"]
            for k, v in B["consistency"].items():
                pr, g = k.split("|")
                out.append(f"| {pr.replace('~', ' vs ')} | {g} | {v['elementwise_corr']:+.3f} | {v['per_case_size_corr']:+.3f} |")
            out += ["", "| base | best G1 model | G1 R² (spectrum, blocked) | folds | explained mean square (×1e-4) |", "|---|---|---|---|---|"]
            for b, v in B.get("g1_physics_vs_llt", {}).items():
                out.append(f"| {LAB.get(b, b)} | {v['best_model']} | {v['r2']:+.4f} | {', '.join(f'{x:+.3f}' for x in v['folds'])} | {1e4 * v['explained_mse']:.2f} |")
            out.append("")
    R4 = {}
    for f in glob.glob(os.path.join(L.OUT, "r4_*.json")):
        r = json.load(open(f, encoding="utf-8")); n = int(os.path.basename(f)[:-5].split("_")[-1]); R4[(r.get("base", os.path.basename(f).split("_")[1]), r["model"], r["group"], n)] = r
    if R4:
        out += ["## Learning curve (R4, blocked CV)", "", "Map values in the 20-component representation at every size (the sub-sample units kept no predictions for the full-map re-score).", "",
                "| base | model | group | 2,000 | 5,000 | 10,000 | 15,000 |", "|---|---|---|---|---|---|---|"]
        for (b, m, g) in sorted({k[:3] for k in R4}):
            if m == "knn" and g == "G3":
                continue                                   # k-NN uses the seed metric only: identical to G1
            for tgt in ("spec", "map"):
                vals = [R4.get((b, m, g, n)) for n in (2000, 5000, 10000, 15000)]
                pick = (lambda v: v.get("map_pc20", v["map"])) if tgt == "map" else (lambda v: v["spec"])
                out.append(f"| {b} | {m} | {g} {tgt} | " + " | ".join(f"{pick(v)['r2']:+.3f}" if v else "" for v in vals) + " |")
        out.append("")
    imp = []
    for g in ("G3", "G4", "G4w"):
        for m in ("knn+gbt", "gbt"):
            r = UN.get(("L1", m, g, "blocked"))
            if r and "perm_sse" in r["info"]:
                base = np.array(r["info"]["base_sse"]); ks = L.K_SPEC_GBT; n = r["n"]
                rows = []
                for nm, v in r["info"]["perm_sse"].items():
                    d = np.array(v) - base
                    rows.append((nm, d[:ks].sum() / (r["spec"]["sst_mse"] * n * 82), d[ks:].sum() / (r["map"]["sst_mse"] * n * 3003)))
                imp.append((g, m, sorted(rows, key=lambda t: -t[1])))
    if imp:
        out += ["## Permutation importance within G3 / G4 (L1, blocked; drop in held-out R² when a feature subgroup is shuffled)", ""]
        for g, m, rows in imp:
            out += [f"**{g}, {m}**", "", "| subgroup | spectrum ΔR² | map ΔR² |", "|---|---|---|"] + [f"| {nm} | {a:+.4f} | {c:+.4f} |" for nm, a, c in rows] + [""]
    open(os.path.join(L.V12, "residual_budget.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print("residual_budget.md written")


if __name__ == "__main__":
    main()
