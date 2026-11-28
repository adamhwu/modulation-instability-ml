"""v4 analysis: metrics tables (val, and test once scored) and all v4 figures.

    python src/v4_analyze.py
Writes results_v4/metrics_v4.md, metrics_v4.json and the figures listed in the brief.
(Rebuilt 02:05 after an encoding error truncated the file; same content as before.)
"""
import os, sys, json, glob, re, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results_v2"); V3 = os.path.join(ROOT, "results_v3"); V4 = os.path.join(ROOT, "results_v4")
COL = dict(data="#222222", mlp="#c76b29", llt="#3a6ea5", delta="#7a3a9a", phys="#5a8a3a", sigma="#999999", other="#b5a23a")
PAPER = dict(map=0.081, spec=0.041)
BASE_RUN = os.environ.get("V4_BASE_RUN", "P3a_s0")      # control shared by P3(a), P4(a), P5(a) while BASE = v2 ABC s0
FLOOR = 0.062                                          # ~0.088/sqrt(2): irreducible per-map variation (assumption 81)
VARIANT_TAGS = ("_sym", "_k82", "_idx", "_small")


def J(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def is_variant(k):
    return any(t in k for t in VARIANT_TAGS)


def collect_val():
    rows = {}
    for k, v in (J(os.path.join(V4, "backfill_val.json")) or {}).items():
        rows[k] = dict(val=v, grad=v.get("grad"), chaos=v.get("chaos"), n_train=v.get("train_n"))
    for d in glob.glob(os.path.join(V4, "P1", "*", "final.json")):
        f = J(d); rows["P1/" + os.path.basename(os.path.dirname(d))] = dict(val=f["val"], n_train=f["n_train"])
    for d in glob.glob(os.path.join(V4, "P2", "delta_*", "final.json")):
        f = J(d); rows["P2/" + os.path.basename(os.path.dirname(d))] = dict(val=f["val"], n_train=f["n_train"], mu=f["mu"], dL_rms=f.get("dL_rms"))
    pb = J(os.path.join(V4, "P2", "physics_base_val.json"))
    if pb:
        for k, v in pb.items():
            rows["P2/" + k] = dict(val=v, n_train=300)
    for d in glob.glob(os.path.join(V4, "runs", "*", "final.json")):
        f = J(d)
        rows["runs/" + f["name"]] = dict(val=f["val"], grad=f.get("grad"), chaos=f.get("chaos"),
                                         n_train=2989 if (f.get("args") or {}).get("train_n") == 3000 else 300,
                                         sec_per_step=f.get("sec_per_step"), steps=f.get("steps"), val_mc1024=f.get("val_mc1024"),
                                         fid_init=f.get("fid_init"), fid_final=f.get("fid_final"), peak_mem_gb=f.get("peak_mem_gb"),
                                         diag=f.get("diag"), noise=(f.get("noise_ase_db_photons"), f.get("noise_white_db_photons")),
                                         learned=f.get("learned"), args=f.get("args"))
    return rows


def pred_path(key):
    tag, name = key.split("/", 1)
    base = {"v2": V2, "v3": V3, "P1": os.path.join(V4, "P1"), "P2": os.path.join(V4, "P2"), "runs": os.path.join(V4, "runs")}.get(tag)
    return os.path.join(base, name, "predictions.npz") if base else None


def ensembles(rows, test):
    """Extra hypothesis X5: average the seed replicas' predictions (valid maps stay valid)."""
    import v4_common as C
    from data import Dataset
    ds = Dataset()
    va = ds.splits["val"]
    ref_v = C.ref_rmse(ds, "val")
    groups = {}
    for k in rows:
        if re.search(r"_s\d+", k) and k.startswith(("P1/", "P2/", "v2/mlp")):
            groups.setdefault(re.sub(r"_s\d+", "", k), []).append(k)
    out, test_out = {}, {}
    tsplit, ref_t = None, None
    for g, ks in groups.items():
        if len(ks) < 2:
            continue
        ps = [pred_path(k) for k in ks]
        if not all(p and os.path.exists(p) for p in ps):
            continue
        zs = [np.load(p) for p in ps]
        sp = np.mean([z["val_spec"] for z in zs], 0); mp = np.mean([z["val_map"] for z in zs], 0)
        out["ens/" + g] = dict(val=C.all_metrics(sp, mp, va["spec"], va["map"], ref_v), n_train=rows[ks[0]].get("n_train"))
        if test:
            tp = [os.path.join(V4, "test_predictions", k.replace("/", "__") + ".npz") for k in ks]
            if all(os.path.exists(p) for p in tp):
                if tsplit is None:
                    os.environ["MI_TEST_UNLOCK"] = "1"
                    tsplit = ds.splits["test"]; ref_t = C.ref_rmse(ds, "test")
                zt = [np.load(p) for p in tp]
                test_out["ens/" + g] = C.all_metrics(np.mean([z["spec"] for z in zt], 0), np.mean([z["map"] for z in zt], 0),
                                                     tsplit["spec"], tsplit["map"], ref_t)
    return out, test_out


METRICS = ("spec_rmse", "map_rmse", "spec_vrmse", "map_vrmse", "spec_skill", "map_skill", "map_valid_frac")


def group(rows, test=None):
    """mean/std over seeds: key with _s<k> removed."""
    g = {}
    for k, r in rows.items():
        base = re.sub(r"_s\d+", "", k)
        g.setdefault(base, []).append((k, r))
    out = {}
    for base, items in g.items():
        def agg(get):
            vals = [get(r) for _, r in items]
            vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
            if not vals:
                return None
            return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None, len(vals))
        o = {}
        for m in METRICS:
            o[m] = agg(lambda r, m=m: r["val"].get(m) if r.get("val") else None)
        o["grad_median"] = agg(lambda r: (r.get("grad") or {}).get("median"))
        o["grad_gt1e3"] = agg(lambda r: (r.get("grad") or {}).get("frac_gt_1e3"))
        o["chaos"] = agg(lambda r: r.get("chaos"))
        o["n_train"] = items[0][1].get("n_train")
        o["members"] = [k for k, _ in items]
        if test is not None:
            for m in METRICS:
                vals = [test[k][m] for k, _ in items if k in test]
                o["test_" + m] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None, len(vals)) if vals else None
        out[base] = o
    return out


def fmt(x, nd=4):
    if x is None:
        return "–"
    m, s, n = x
    if s is None:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def fmtp(x):
    if x is None:
        return "–"
    return f"{100 * x[0]:.0f}%"


SECTIONS = [
    ("Reference and v2/v3 models (backfilled)", lambda k: k.startswith(("v2/", "v3/", "reference"))),
    ("P1: valid-by-construction LLᵀ network vs paper-style MLP", lambda k: k.startswith("P1/") and not is_variant(k)),
    ("P2: physics + learned correction δ", lambda k: k.startswith("P2/") and not is_variant(k)),
    ("P3: regime fix", lambda k: k.startswith("runs/P3")),
    ("P4: layer spacing", lambda k: k.startswith("runs/P4")),
    ("P5: multi-scale DEL", lambda k: k.startswith("runs/P5")),
    ("P6: entropy-guided branching in the sigma cone", lambda k: k.startswith("runs/P6")),
    ("Extra hypotheses", lambda k: k.startswith(("runs/X", "ens/")) or (k.startswith(("P1/", "P2/")) and is_variant(k))),
]


def table(groups, keys, test):
    hdr = "| model | n train | val spec | val map | val VRMSE spec / map | val skill spec / map | valid maps |"
    sep = "|---|---|---|---|---|---|---|"
    if test:
        hdr += " test spec | test map | test skill spec / map | test valid |"
        sep += "---|---|---|---|"
    hdr += " ‖g‖ median | steps > 1e3 | chaos |"
    sep += "---|---|---|"
    lines = [hdr, sep]
    for k in keys:
        o = groups[k]
        n = o["members"]
        line = (f"| {k}{' (' + str(len(n)) + ' seeds)' if len(n) > 1 else ''} | {o['n_train'] or '–'} | {fmt(o['spec_rmse'])} | {fmt(o['map_rmse'])} | "
                f"{fmt(o['spec_vrmse'], 3)} / {fmt(o['map_vrmse'], 3)} | {fmt(o['spec_skill'], 3)} / {fmt(o['map_skill'], 3)} | {fmtp(o['map_valid_frac'])} |")
        if test:
            line += (f" {fmt(o.get('test_spec_rmse'))} | {fmt(o.get('test_map_rmse'))} | {fmt(o.get('test_spec_skill'), 3)} / "
                     f"{fmt(o.get('test_map_skill'), 3)} | {fmtp(o.get('test_map_valid_frac'))} |")
        line += f" {fmt(o['grad_median'], 2) if o['grad_median'] else '–'} | {fmtp(o['grad_gt1e3'])} | {fmt(o['chaos'], 2) if o['chaos'] else '–'} |"
        lines.append(line)
    return "\n".join(lines)


def main():
    rows = collect_val()
    test = J(os.path.join(V4, "test_results.json"))
    ens, ens_t = ensembles(rows, test)
    rows.update(ens)
    if test:
        test.update(ens_t)
    groups = group(rows, test)
    if test:   # test-only entries (reference, physics cache, mc1024 variants)
        for k, v in test.items():
            if k.startswith("_") or re.sub(r"_s\d+", "", k) in groups:
                continue
            groups[k] = {m: None for m in METRICS + ("grad_median", "grad_gt1e3", "chaos")}
            groups[k].update({"test_" + m: (v[m], None, 1) for m in METRICS}, n_train=None, members=[k])
    md = ["# v4 metrics", "",
          "- **Units:** RMSE in the paper's units. VRMSE as defined in The Well (maps: off-diagonal |i−j| > 4). Skill = 1 − (RMSE/RMSE_train-mean)². Valid = predicted map is a valid correlation matrix (min eigenvalue ≥ −1e-3).",
          "- **Seeds:** mean ± std over seeds where several were run. New P3–P6 models are 1 seed unless stated.",
          "- **Validation:** val = 100 cases (train-mean: spectrum 0.0846, map 0.0988). The physics models were validated at 1,024 shots.",
          "- **Test:** 200 cases, scored once, at the end." if test else "- Test not scored yet.",
          f"- **Paper (2-seed experiment, ~57k train, 3,000 val):** map 8.1%, spectrum 4.1%. **Irreducible per-map variation in the data:** ≈ {FLOOR:.3f} (assumption 81).", ""]
    for title, sel in SECTIONS:
        keys = sorted(k for k in groups if sel(k))
        if not keys:
            continue
        md += [f"## {title}", "", table(groups, keys, test is not None), ""]
    with open(os.path.join(V4, "metrics_v4.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(V4, "metrics_v4.json"), "w", encoding="utf-8") as f:
        json.dump(dict(groups=groups, rows={k: {kk: vv for kk, vv in v.items() if kk != "args"} for k, v in rows.items()}), f, indent=1, default=str)
    plots(rows, groups, test)
    print("wrote metrics_v4.md and figures")


# ------------------------------------------------------------------------------ figures
def plots(rows, groups, test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    learning_curve(plt, groups, test)
    delta_map(plt, rows)
    spacing(plt)
    multiscale(plt)
    branching(plt)
    example_maps(plt, rows)


def g_or(groups, k, m, test=False):
    o = groups.get(k)
    if not o:
        return None
    return o.get(("test_" if test else "") + m)


def best_delta(keys_or_rows, n, score):
    cands = [k for k in keys_or_rows if k.startswith(f"P2/delta_n{n}_mu") and not is_variant(k) and "_ev500" not in k]
    return min(cands, key=score) if cands else None


def learning_curve(plt, groups, test):
    for use_test in ([False, True] if test else [False]):
        fig, ax = plt.subplots(1, 2, figsize=(13, 6.2))
        series = [
            ("paper-style MLP", COL["mlp"], "o", [("v2/mlp", 300), ("v2/mlp_n3000", 2989), ("P1/paper_nfull", 59700)]),
            ("LLᵀ MLP (valid maps)", COL["llt"], "s", [("P1/llt_n300", 300), ("P1/llt_n2989", 2989), ("P1/llt_nfull", 59700)]),
            ("LLᵀ + exchange symmetry (extra)", "#6fa3d6", "D", [("P1/llt_n300_sym", 300), ("P1/llt_n2989_sym", 2989), ("P1/llt_nfull_sym", 59700)]),
            ("LLᵀ k=82 + symmetry + case index (extra; 300-case point without index)", "#1d3f66", "X", [("P1/llt_n300_k82_sym", 300), ("P1/llt_n2989_k82_sym_idx", 2989), ("P1/llt_nfull_k82_sym_idx", 59700)]),
        ]
        dl = []
        for n in (300, 2989):
            b = best_delta(groups, n, lambda k: groups[k]["map_rmse"][0] + groups[k]["spec_rmse"][0])
            if b:
                dl.append((b, n))
        series.append(("physics + δ (best μ on val)", COL["delta"], "^", dl))
        series.append(("physics ABC (Monte Carlo)", COL["phys"], "v", [("v2/ABC", 300), ("v2/LC_n3000", 2989)]))
        series.append(("physics sigma cone", COL["sigma"], "P", [("v3/SIGMA", 300), ("v3/SIGMA_3K", 2989)]))
        for j, m in enumerate(("map_rmse", "spec_rmse")):
            a = ax[j]
            for lab, c, mk, pts in series:
                xs, ys, es = [], [], []
                for k, n in pts:
                    v = g_or(groups, k, m, use_test)
                    if v:
                        xs.append(n); ys.append(v[0]); es.append(v[1] or 0)
                if xs:
                    a.errorbar(xs, ys, yerr=es, color=c, marker=mk, lw=2, ms=6, capsize=3, label=lab)
            if use_test:
                ref = (test.get("reference/train_mean") or {}).get(m)
            else:
                ref = 0.0988 if m == "map_rmse" else 0.0846
            if ref:
                a.axhline(ref, color="#999", ls="--", lw=1, label="train-mean predictor")
            a.plot([57000], [PAPER["map" if m == "map_rmse" else "spec"]], "*", color="#222", ms=12, label="paper (3,000 val cases)")
            if m == "map_rmse":
                a.axhline(FLOOR, color="#222", ls=":", lw=1, label="rough irreducible per-map variation (≈0.062, from measured near-duplicates)")
            a.set_xscale("log"); a.set_xlabel("training cases")
            a.set_ylabel(("test" if use_test else "val") + (" map RMSE" if m == "map_rmse" else " spectrum RMSE"))
            a.set_title("Correlation map" if m == "map_rmse" else "Mean spectrum")
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
        fig.suptitle(f"Learning curves, {'test (200 cases, scored once)' if use_test else 'val (100 cases)'}; mean ± std over 3 seeds where available")
        fig.tight_layout(rect=[0, 0.17, 1, 0.97])
        fig.savefig(os.path.join(V4, "learning_curve_v4" + ("_test" if use_test else "") + ".png"), dpi=120)
        plt.close(fig)


def delta_map(plt, rows):
    from data import Dataset
    ds = Dataset(); va = ds.splits["val"]
    best = best_delta(rows, 2989, lambda k: rows[k]["val"]["map_rmse"] + rows[k]["val"]["spec_rmse"])
    if not best:
        return
    z = np.load(os.path.join(V4, "P2", best.split("/")[1], "predictions.npz"))
    phys_err = np.abs(z["val_base_map"] - va["map"]).mean(0)
    dmag = np.abs(z["val_map"] - z["val_base_map"]).mean(0)
    fin_err = np.abs(z["val_map"] - va["map"]).mean(0)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    vmax = max(phys_err.max(), fin_err.max())
    for a, img, t in ((ax[0], phys_err, "mean |physics (rank 32) − data| (val)"), (ax[1], dmag, "mean |δ effect| = |final − physics|"),
                      (ax[2], fin_err, "mean |physics + δ − data|")):
        im = a.imshow(img, origin="lower", cmap="magma", vmin=0, vmax=vmax if a is not ax[1] else dmag.max())
        a.set_title(t, fontsize=9); a.set_xlabel("pixel (0 = 1566 nm ... 81 = 1556 nm)"); plt.colorbar(im, ax=a, fraction=0.046)
    a = ax[3]
    a.plot(np.abs(z["val_base_spec"] - va["spec"]).mean(0), color=COL["phys"], lw=2, label="|physics − data|")
    a.plot(np.abs(z["val_spec"] - z["val_base_spec"]).mean(0), color=COL["delta"], lw=2, label="|δ spectrum|")
    a.plot(np.abs(z["val_spec"] - va["spec"]).mean(0), color="#222", lw=1.5, ls="--", label="|physics + δ − data|")
    a.set_xlabel("detector pixel (0 = 1566 nm ... 81 = 1556 nm, labelled axis)"); a.set_title("Spectrum"); a.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Where the learned correction acts: {best} (val, 100 cases)")
    fig.tight_layout(); fig.savefig(os.path.join(V4, "delta_map.png"), dpi=120); plt.close(fig)


def spacing(plt):
    prof = J(os.path.join(V4, "p0b_profiles.json"))
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax[0].axhline(2.5, color="#999", lw=2, label="uniform, 154 layers")
    ax[0].axhline(5.0, color="#222", lw=2, ls="--", label="uniform, 77 layers")
    for nm, c, lab in (("P4c_s0", COL["llt"], "adaptive 77 (step-doubling)"), ("P4d_s0", COL["mlp"], "learned 77 (best-val state)")):
        f = J(os.path.join(V4, "runs", nm, "final.json"))
        if f and f.get("zb_m"):
            zb = np.asarray(f["zb_m"]); ax[0].step(zb[:-1], np.diff(zb), where="post", color=c, lw=2, label=lab)
        zi = J(os.path.join(V4, "runs", nm, "zgrid_init.json"))
        if nm == "P4d_s0" and zi:
            zb = np.asarray(zi["zb_m"]); ax[0].step(zb[:-1], np.diff(zb), where="post", color=c, lw=1, ls=":", label="learned 77 (init)")
            h = J(os.path.join(V4, "runs", nm, "history.json"))
            hh = [r for r in (h or []) if "dz_m" in r]
            if hh:
                d = np.asarray(hh[-1]["dz_m"]); zb = np.concatenate([[0], np.cumsum(d)])
                ax[0].step(zb[:-1], d, where="post", color=c, lw=1, ls="--", label=f"learned 77 (end of training, step {hh[-1]['step']})")
    ax[0].set_ylabel("layer length Δz (m)"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("Layer spacing along the fibre (P4)")
    if prof:
        sd = prof["step_doubling"]
        ax[1].semilogy(sd["z_m"], sd["rel_band"], color=COL["llt"], lw=2, label="step-doubling surprise (MI band)")
        ax[1].semilogy(sd["z_m"], sd["rel_full"], color="#999", lw=2, label="step-doubling surprise (full field)")
        ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_ylabel("relative difference"); ax[1].set_xlabel("z (m)")
    fig.tight_layout(); fig.savefig(os.path.join(V4, "spacing_vs_z.png"), dpi=120); plt.close(fig)


def multiscale(plt):
    runs = [("P5a", "single scale (s = 1)", COL["llt"]), ("P5b", "multi-scale (s = 1, 2, 4)", COL["mlp"]), ("P5c", "coarse only (s = 2, 4)", COL["delta"])]
    alt = {"P5a": BASE_RUN, "P5b": "P5b_s0", "P5c": "P5c_s0"}
    fs = {}
    for nm, _, _ in runs:
        f = J(os.path.join(V4, "runs", alt.get(nm, nm), "final.json"))
        if f:
            fs[nm] = f
    if not fs:
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for nm, lab, c in runs:
        f = fs.get(nm)
        if not f or "del_profile" not in f:
            continue
        for s, ls in (("1", "-"), ("2", "--"), ("4", ":")):
            p = f["del_profile"].get(s)
            if p:
                z = (np.arange(len(p["rel"])) + 1) * 2.5 * int(s)
                ax[0].semilogy(z, p["rel"], color=c, ls=ls, lw=1.5, label=f"{nm} {lab}" if s == "1" else None)
    ax[0].axvline(51 * 2.5, color="#999", lw=1, ls="-.")
    ax[0].annotate("learned branch starts (layer 51)", (51 * 2.5, 2e-3), xytext=(4, 0), textcoords="offset points", fontsize=7)
    ax[0].set_xlabel("z (m)"); ax[0].set_ylabel("relative DEL residual (MI band)"); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("Per-scale residual profiles after training\n(solid s = 1, dashed s = 2, dotted s = 4)")
    names = [nm for nm, _, _ in runs if nm in fs]
    x = np.arange(len(names))
    ax[1].bar(x - 0.2, [fs[n]["val"]["map_rmse"] for n in names], 0.4, color=COL["llt"], label="val map RMSE")
    ax[1].bar(x + 0.2, [fs[n]["val"]["spec_rmse"] for n in names], 0.4, color=COL["mlp"], label="val spectrum RMSE")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names); ax[1].legend(frameon=False, fontsize=8); ax[1].set_ylim(0.05, 0.11)
    ax[1].set_title("Accuracy (seed 0)")
    ax[2].bar(x, [fs[n]["chaos"] for n in names], 0.5, color=COL["delta"])
    for xi, n in zip(x, names):
        ax[2].annotate(f"median ‖g‖ {fs[n]['grad']['median']:.1f}", (xi, fs[n]["chaos"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax[2].axhline(4.9, color="#222", ls=":", lw=1); ax[2].set_xticks(x); ax[2].set_xticklabels(names)
    ax[2].set_ylabel("chaos score (fibre = 4.9, dotted)"); ax[2].set_title("Stability")
    fig.tight_layout(); fig.savefig(os.path.join(V4, "multiscale_del.png"), dpi=120); plt.close(fig)


def branching(plt):
    runs = [("P6a", "fixed 65 paths", COL["llt"]), ("P6b", "regrow at dH/dz peaks", COL["mlp"]), ("P6c", "regrow at 1/3, 2/3 depth", COL["delta"])]
    fs = {nm: J(os.path.join(V4, "runs", nm + "_s0", "final.json")) for nm, _, _ in runs}
    hs = {nm: J(os.path.join(V4, "runs", nm + "_s0", "history.json")) for nm, _, _ in runs}
    if not any(fs.values()):
        return
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    for nm, lab, c in runs:
        h = hs.get(nm)
        if h:
            ax[0].plot([r["step"] for r in h], [r["val_map"] for r in h], color=c, lw=2, label=f"{nm}: {lab}")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("val map RMSE (deterministic)"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Training (1 seed each)")
    names = [nm for nm, _, _ in runs if fs.get(nm)]
    x = np.arange(len(names))
    ax[1].bar(x - 0.2, [fs[n]["fid_init"]["map_gap"] for n in names], 0.4, color="#999", label="untrained")
    ax[1].bar(x + 0.2, [fs[n]["fid_final"]["map_gap"] for n in names], 0.4, color=COL["llt"], label="trained")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names); ax[1].set_ylabel("map gap to 4,096-shot Monte Carlo")
    ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("Statistical fidelity (10 val cases)")
    ax[2].bar(x - 0.2, [fs[n]["val"]["map_rmse"] for n in names], 0.4, color=COL["llt"], label="deterministic cone")
    ax[2].bar(x + 0.2, [fs[n]["val_mc1024"]["map_rmse"] for n in names], 0.4, color=COL["mlp"], label="same parameters, 1,024 MC shots")
    ax[2].set_ylim(0.09, 0.125); ax[2].set_xticks(x); ax[2].set_xticklabels(names); ax[2].set_ylabel("val map RMSE")
    ax[2].legend(frameon=False, fontsize=8); ax[2].set_title("Accuracy")
    ax[3].bar(x, [fs[n]["sec_per_step"] for n in names], 0.5, color="#555")
    for xi, n in zip(x, names):
        ax[3].annotate(f"peak {fs[n]['peak_mem_gb']:.1f} GB", (xi, fs[n]["sec_per_step"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax[3].set_xticks(x); ax[3].set_xticklabels(names); ax[3].set_ylabel("seconds per step (batch 4)"); ax[3].set_title("Cost")
    fig.tight_layout(); fig.savefig(os.path.join(V4, "branching.png"), dpi=120); plt.close(fig)


def example_maps(plt, rows):
    from data import Dataset
    ds = Dataset(); va = ds.splits["val"]
    cols = [("data", None)]
    cols.append(("MLP (300 cases)", np.load(os.path.join(V2, "mlp_s0", "predictions.npz"))["val_map"]))
    cols.append(("physics ABC s0 (300)", np.load(os.path.join(V2, "ABC_s0", "predictions.npz"))["val_map"]))
    best = best_delta(rows, 300, lambda k: rows[k]["val"]["map_rmse"] + rows[k]["val"]["spec_rmse"])
    if best:
        cols.append((f"physics + δ ({best.split('/')[1]})", np.load(os.path.join(V4, "P2", best.split("/")[1], "predictions.npz"))["val_map"]))
    rk = [k for k in rows if re.match(r"runs/P[456]", k)]
    if rk:
        b = min(rk, key=lambda k: rows[k]["val"]["map_rmse"] + rows[k]["val"]["spec_rmse"])
        cols.append((f"best P4–P6: {b.split('/')[1]}", np.load(os.path.join(V4, "runs", b.split("/")[1], "predictions.npz"))["val_map"]))
    pf = os.path.join(V4, "P1", "llt_nfull_s0", "predictions.npz")
    if os.path.exists(pf):
        cols.append(("LLᵀ network, all 59,700 cases (extra)", np.load(pf)["val_map"]))
    cases = [0, 25, 50, 75]
    fig, ax = plt.subplots(len(cases), len(cols), figsize=(3.1 * len(cols), 3.0 * len(cases)))
    for i, c in enumerate(cases):
        for j, (lab, mp) in enumerate(cols):
            img = va["map"][c] if mp is None else mp[c]
            a = ax[i, j]
            a.imshow(2 * img - 1, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(lab, fontsize=8)
            if mp is not None:
                a.text(2, 74, f"RMSE {np.sqrt(((mp[c] - va['map'][c]) ** 2).mean()):.3f}", fontsize=7, color="k",
                       bbox=dict(facecolor="white", alpha=0.7, lw=0))
            if j == 0:
                a.set_ylabel(f"val case {c}")
    fig.suptitle("Example correlation maps (val), colour = Pearson r from −1 (blue) to +1 (red); pixel 0 = 1566 nm (bottom/left)")
    fig.tight_layout(); fig.savefig(os.path.join(V4, "maps_val_v4.png"), dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
