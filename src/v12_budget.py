"""v12 R3 + R5: variance budget per base model, where the predictable part lives, and consistency across base models.

    python src/v12_budget.py        (CPU; reads results_v12/r2/*.json and the held-out prediction files)
Budget (blocked CV, per base model, spectrum and map), as fractions of the total residual second moment E[r^2]:
  bias        mean residual (constant), |mean r|^2 / E[r^2] on the pool
  G1 ... G5   explained variance of each group's increment: (1 - bias) x [R*(g) - R*(g-1)], R*(g) = best residual model
              of group g, made monotone over the cumulative groups (R*(g) = max(R*(g-1), best R^2(g)))
              (G4 = online track, G5 = diagnostic: uses the case's own measurement)
  sampling    the physics model's own Monte Carlo variance at 512 shots (2,000 cases predicted twice)
  remainder   the rest; its data part sqrt((remainder) E[r^2]) is compared with the pair floors
Writes results_v12/residual_budget.json and residual_budget.md.
"""
import os, sys, json, math, glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L
import v5_common as C

BASES = tuple(b for b in ("L1", "S3", "LLT", "BR") if os.path.exists(os.path.join(L.CA, f"pred_{b}.npz")))
MODELS = ("knn", "gbt", "mlp", "knn+gbt", "knn+mlp")


def load_units():
    U = {}
    for f in glob.glob(os.path.join(L.OUT, "r2_*.json")):
        r = json.load(open(f, encoding="utf-8"))
        U[(r["base"], r["model"], r["group"], r["scheme"])] = r
    return U


def mc_var(base):
    z = np.load(os.path.join(L.CA, f"pred_{base}.npz"))
    if "mc_idx" not in z.files:
        return 0.0, 0.0
    U = z["U"]; j = np.searchsorted(U, z["mc_idx"])
    vs = float(((z["spec"][j].astype(np.float64) - z["mc_spec"].astype(np.float64)) ** 2).mean() / 2)
    vm = float(((z["mapu"][j].astype(np.float32) - z["mc_mapu"].astype(np.float32)) ** 2).astype(np.float64).mean() / 2)
    return vs, vm


def main():
    UN = load_units()
    fl = json.load(open(os.path.join(L.V12, "floor_v12.json"), encoding="utf-8"))
    out = dict(floors=dict(spec=dict(seeds_only=fl["spec"]["floor"], near_0_10=float(np.mean(fl["spec"]["by_separation"]["floor"][:2]))),
                           map=dict(seeds_only=fl["map"]["floor"], near_0_10=float(np.mean(fl["map"]["by_separation"]["floor"][:2])))), bases={})
    for b in BASES:
        D = L.Data(b)
        vs, vm = mc_var(b)
        rb = {}
        for tgt, Y, mc in (("spec", D.Ys, vs), ("map", D.Rm, vm)):
            Y = Y.astype(np.float64)
            E2 = float((Y ** 2).mean()); mu = Y.mean(0); bias = float((mu ** 2).mean() / E2)
            rec = dict(rms=math.sqrt(E2), E2=E2, bias=bias, mc_var=mc, mc_share=mc / E2, schemes={})
            for sc in ("blocked", "random"):
                best, Rs, inc, table = 0.0, {}, {}, {}
                for g in L.GROUPS:
                    cand = {m: UN[(b, m, g, sc)][tgt]["r2"] for m in MODELS if (b, m, g, sc) in UN}
                    table[g] = {m: dict(r2=UN[(b, m, g, sc)][tgt]["r2"], fold_min=UN[(b, m, g, sc)][tgt]["r2_fold_min"], fold_max=UN[(b, m, g, sc)][tgt]["r2_fold_max"],
                                        fold_sd=UN[(b, m, g, sc)][tgt]["r2_fold_sd"]) for m in cand}
                    if not cand:
                        continue
                    m_best = max(cand, key=cand.get)
                    new = max(best, cand[m_best])
                    inc[g] = dict(share=(1 - bias) * (new - best), best_model=m_best, best_r2=cand[m_best], envelope_r2=new)
                    best = new
                expl = sum(v["share"] for v in inc.values())
                expl_online = sum(v["share"] for g, v in inc.items() if g != "G5")
                rem = 1 - bias - expl - rec["mc_share"]
                rem_online = 1 - bias - expl_online - rec["mc_share"]
                rem_g1 = 1 - bias - inc.get("G1", {}).get("share", 0.0) - rec["mc_share"]
                rec["schemes"][sc] = dict(table=table, increments=inc, remainder=rem, remainder_online=rem_online,
                                          remainder_rms_seeds_only=math.sqrt(max(rem_g1, 0) * E2), remainder_rms_online=math.sqrt(max(rem_online, 0) * E2),
                                          remainder_rms_with_diag=math.sqrt(max(rem, 0) * E2))
                # agent addition: G4w = G4 + window means of earlier residuals (online), on top of the G4 envelope
                cw = {m: UN[(b, m, "G4w", sc)][tgt]["r2"] for m in MODELS if (b, m, "G4w", sc) in UN}
                if cw and "G4" in inc:
                    mw = max(cw, key=cw.get)
                    extra = (1 - bias) * max(0.0, cw[mw] - inc["G4"]["envelope_r2"])
                    table["G4w"] = {m: dict(r2=UN[(b, m, "G4w", sc)][tgt]["r2"], fold_min=UN[(b, m, "G4w", sc)][tgt]["r2_fold_min"], fold_max=UN[(b, m, "G4w", sc)][tgt]["r2_fold_max"]) for m in cw}
                    rec["schemes"][sc]["G4w"] = dict(best_model=mw, best_r2=cw[mw], extra_share=extra, remainder_online_ext=rem_online - extra,
                                                     remainder_rms_online_ext=math.sqrt(max(rem_online - extra, 0) * E2))
            rb[tgt] = rec
        out["bases"][b] = rb
        print(f"[{b}] spectrum rms {rb['spec']['rms']:.4f} bias {rb['spec']['bias']:.3f} mc {rb['spec']['mc_share']:.3f} | blocked increments " +
              " ".join(f"{g} {v['share']:+.3f} ({v['best_model']})" for g, v in rb['spec']['schemes']['blocked']['increments'].items()) +
              f" | remainder rms seeds-only {rb['spec']['schemes']['blocked']['remainder_rms_seeds_only']:.4f}, online {rb['spec']['schemes']['blocked']['remainder_rms_online']:.4f}", flush=True)
        print(f"[{b}] map      rms {rb['map']['rms']:.4f} bias {rb['map']['bias']:.3f} mc {rb['map']['mc_share']:.3f} | blocked increments " +
              " ".join(f"{g} {v['share']:+.3f} ({v['best_model']})" for g, v in rb['map']['schemes']['blocked']['increments'].items()) +
              f" | remainder rms seeds-only {rb['map']['schemes']['blocked']['remainder_rms_seeds_only']:.4f}, online {rb['map']['schemes']['blocked']['remainder_rms_online']:.4f}", flush=True)
        del D
    # ------------------------------------------------ R5 consistency of the explained parts (held-out predictions)
    cons = {}
    preds = {}
    for b in BASES:
        D = L.Data(b, need_map=False)
        for g in ("G1", "G4"):
            r = out["bases"][b]["spec"]["schemes"]["blocked"]["increments"].get(g)
            cand = {m: UN[(b, m, g, "blocked")]["spec"]["r2"] for m in MODELS if (b, m, g, "blocked") in UN}
            if not cand:
                continue
            m = max(cand, key=cand.get)
            p = np.load(os.path.join(L.OUT, f"pred_r2_{b}_{m}_{g}_blocked.npz"))["spec"].astype(np.float64)
            e = np.zeros_like(p)
            for tr, te, _, _ in L.folds(D.R, "blocked"):
                e[te] = p[te] - D.Ys[tr].mean(0)
            preds[(b, g)] = e
    for g in ("G1", "G4"):
        for i, a in enumerate(BASES):
            for c in BASES[i + 1:]:
                if (a, g) in preds and (c, g) in preds:
                    x, y = preds[(a, g)], preds[(c, g)]
                    cons[f"{a}~{c}|{g}"] = dict(elementwise_corr=float((x * y).sum() / math.sqrt((x * x).sum() * (y * y).sum())),
                                                per_case_size_corr=float(np.corrcoef((x * x).sum(1), (y * y).sum(1))[0, 1]))
    out["consistency"] = cons
    # physics vs LL^T at G1 (explained variance in absolute units, per fold)
    g1 = {}
    for b in BASES:
        rec = out["bases"][b]["spec"]
        cand = {m: UN[(b, m, "G1", "blocked")] for m in MODELS if (b, m, "G1", "blocked") in UN}
        if cand:
            m = max(cand, key=lambda k: cand[k]["spec"]["r2"])
            g1[b] = dict(best_model=m, r2=cand[m]["spec"]["r2"], folds=cand[m]["spec"]["r2_folds"], explained_mse=cand[m]["spec"]["r2"] * cand[m]["spec"]["sst_mse"])
    out["g1_physics_vs_llt"] = g1
    C.jdump(out, os.path.join(L.V12, "residual_budget.json"))
    print(json.dumps(cons, indent=1))


if __name__ == "__main__":
    main()
