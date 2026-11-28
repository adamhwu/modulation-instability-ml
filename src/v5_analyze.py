"""v5 analysis: tables (results_v5/metrics_v5.md, .json) and figures.

    python src/v5_analyze.py            # CPU only; safe to run while a GPU job is running
Reads results_v5/runs/*/final.json, results_v5/ref/*/final.json and, when present,
results_v5/final/results_final.json (written once by v5_final.py).  Never reads test/band labels,
except the 4 test cases shown in example_maps_v5.png (only after the final scoring exists).
"""
import os, sys, json, glob, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V5 = os.path.join(ROOT, "results_v5")
FIN = os.path.join(V5, "final", "results_final.json")
SKIP = ("smoke", "pilot", "timing", "xflat")
if os.environ.get("MI_ANALYZE_TEST") == "1":          # code check on pilot / smoke runs, output to the scratch folder
    SKIP = ("zzz",)
ARM_ORDER = ["llt", "llt_drift", "a", "b1", "b2", "c", "d", "e", "a300", "b2300", "llt_train300", "b2k001", "b2k1", "b1x", "b2m", "c2"]
ARM_LABEL = {"llt": "LLᵀ reference (no index)", "llt_drift": "LLᵀ + drift spline g(n)", "a": "(a) single route, 77 layers", "b1": "(b1) three routes",
             "b2": "(b2) three routes + gates", "c": "(c) shot splitting on (a)", "d": "(d) b2, shared parameters", "e": "(e) b2, no ΔL",
             "a300": "(a) at 300 cases", "b2300": "(b2) at 300 cases", "llt_train300": "LLᵀ at 300 cases", "b2k001": "(b2) κ = 0.01", "b2k1": "(b2) κ = 1",
             "b2m": "(b2) mean-field consistency (extra)", "c2": "(c) splits at 135 m and 255 m (extra)", "b1x": "(b1) + data loss on the fine route alone (extra)", "mean_train": "train-mean predictor", "mean_train300": "train-mean predictor (300)"}
RC = ["#3a6ea5", "#c76b29", "#7a9a3a"]            # R1 fine, R2 medium, R3 coarse
RN = ["R1 (77 layers, 5 m)", "R2 (39 layers, 9.9 m)", "R3 (20 layers, 19.25 m)"]


def arm_of(name):
    return name.rsplit("_s", 1)[0]


OUT = os.environ.get("MI_ANALYZE_OUT", V5)


def load():
    runs, refs = {}, {}
    for f in sorted(glob.glob(os.path.join(V5, "runs", "*", "final.json"))):
        n = os.path.basename(os.path.dirname(f))
        if not n.startswith(SKIP):
            runs[n] = json.load(open(f, encoding="utf-8"))
    for f in sorted(glob.glob(os.path.join(V5, "ref", "*", "final.json"))):
        refs[os.path.basename(os.path.dirname(f))] = json.load(open(f, encoding="utf-8"))
    fin = json.load(open(FIN, encoding="utf-8")) if os.path.exists(FIN) else None
    return runs, refs, fin


def by_arm(d):
    out = {}
    for n in d:
        out.setdefault(arm_of(n), []).append(n)
    return {a: out[a] for a in ARM_ORDER if a in out} | {a: v for a, v in out.items() if a not in ARM_ORDER}


def ms(vals, fmt="{:.4f}"):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return "—"
    if len(vals) == 1:
        return fmt.format(vals[0])
    return fmt.format(np.mean(vals)) + " ± " + fmt.format(np.std(vals, ddof=1))


def lab(a):
    return ARM_LABEL.get(a, a)


def tables(runs, refs, fin):
    L = ["# v5 metrics", "",
         "Units: spectra on the v1–v4 global scale, maps as (r + 1)/2. Skill = 1 − (RMSE / RMSE of the train-mean predictor)². "
         "VRMSE as in The Well; maps off-diagonal, |i − j| > 4. Valid = share of maps with min eigenvalue ≥ −1e-3. "
         "\"±\" is the standard deviation across seeds; square brackets are bootstrap 95% intervals over cases (1,000 resamples) of the seed-averaged error.", ""]
    J = dict(val={}, test={}, band={})
    # ---------------- val (selection set)
    L += ["## Selection set: non-band val (70 cases)", "",
          "| model | seeds | spec RMSE | map RMSE | map skill | valid | best step |", "|---|---|---|---|---|---|---|"]
    ra, fa = by_arm(refs), by_arm(runs)
    for a, ns in ra.items():
        v = [refs[n]["val_nb"] for n in ns]
        L.append(f"| {lab(a)} | {len(ns)} | {ms([x['spec_rmse'] for x in v])} | {ms([x['map_rmse'] for x in v])} | {ms([x['map_skill'] for x in v], '{:+.3f}')} | "
                 f"{np.mean([x['map_valid_frac'] for x in v]):.2f} | {', '.join(str(refs[n]['best_step']) for n in ns)} |")
        J["val"][a] = dict(spec=float(np.mean([x['spec_rmse'] for x in v])), map=float(np.mean([x['map_rmse'] for x in v])), n=len(ns))
    for a, ns in fa.items():
        v = [runs[n]["val_nb"] for n in ns]
        L.append(f"| {lab(a)} | {len(ns)} | {ms([x['spec_rmse'] for x in v])} | {ms([x['map_rmse'] for x in v])} | {ms([x['map_skill'] for x in v], '{:+.3f}')} | "
                 f"{np.mean([x['map_valid_frac'] for x in v]):.2f} | {', '.join(str(runs[n]['best_step']) for n in ns)} |")
        J["val"][a] = dict(spec=float(np.mean([x['spec_rmse'] for x in v])), map=float(np.mean([x['map_rmse'] for x in v])), n=len(ns))
    # ---------------- training behaviour
    L += ["", "## Training behaviour of the physics arms", "",
          "| arm | seeds | grad norm median | steps with ‖g‖ > 1e3 | skipped steps | chaos (output) | chaos per route | s / step | peak GPU memory | minutes / run |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a, ns in fa.items():
        f = [runs[n] for n in ns]
        ch = [x.get("chaos", {}).get("out") for x in f]
        chr_ = [x.get("chaos", {}).get("routes") for x in f if x.get("chaos")]
        cr = " / ".join(f"{np.mean([c[r] for c in chr_]):.2f}" for r in range(len(chr_[0]))) if chr_ and len(chr_[0]) > 1 else "—"
        L.append(f"| {lab(a)} | {len(ns)} | {ms([x['grad']['median'] for x in f], '{:.1f}')} | {100 * np.mean([x['grad']['frac_gt_1e3'] for x in f]):.2f}% | "
                 f"{sum(x['skipped'] for x in f)} | {ms(ch, '{:.2f}')} | {cr} | {np.mean([x['sec_per_step'] for x in f]):.2f} | "
                 f"{np.max([x['peak_mem_gb'] or 0 for x in f]):.1f} GB | {np.mean([x['minutes'] for x in f]):.0f} |")
    L += ["", "## Learned shared calibration (seed means; start: γP0 49.99 /km, noise −37.4 dB, seed −25 dB, jitter 0.3%)", "",
          "| arm | γP0 (/km) | input noise (dB) | seed level (dB) | pump jitter | detector blur (nm) | detector noise |", "|---|---|---|---|---|---|---|"]
    for a, ns in fa.items():
        D = [runs[n].get("describe", {}).get("learned") for n in ns]
        D = [d for d in D if d]
        if D:
            g = lambda k: np.mean([d[k] for d in D])
            L.append(f"| {lab(a)} | {g('gP0'):.2f} | {g('noise_db'):.1f} | {g('seed_db'):.1f} | {100 * g('pump_jitter'):.2f}% | {g('det_fwhm'):.3f} | {g('det_noise'):.3f} |")
    # ---------------- final (test + band)
    if fin:
        A, M = fin["arms"], fin["models"]

        def row(a, part):
            x = A[a][part]; ci = x["ci95_seedmean"]; sd = x["seed_sd"]
            s = lambda k: (f"{x[k]:.4f}" + (f" ± {sd[k]:.4f}" if sd.get(k) is not None else "") + f" [{ci[k][0]:.4f}, {ci[k][1]:.4f}]")
            return f"| {lab(a)} | {A[a]['n_seeds']} | {s('spec_rmse')} | {s('map_rmse')} | {x['map_vrmse']:.3f} | {x['spec_skill']:+.3f} | {x['map_skill']:+.3f} | {x['map_valid_frac']:.2f} |"
        order = [a for a in ARM_ORDER if a in A] + [a for a in A if a not in ARM_ORDER and "__R" not in a]
        for part, title in (("test", f"Standard test set ({fin['meta']['n_test']} cases, {fin['meta']['n_test_band']} of them band cases)"),
                            ("band", f"Bonus band set ({fin['meta']['n_band']} band cases; either seed above 1555.55 nm, never trained on)")):
            L += ["", f"## {title}", "", "| model | seeds | spec RMSE | map RMSE | map VRMSE | spec skill | map skill | valid |", "|---|---|---|---|---|---|---|---|"]
            for k in ("mean_train",):
                if k in M:
                    x = M[k][part]
                    L.append(f"| {lab(k)} | — | {x['spec_rmse']:.4f} | {x['map_rmse']:.4f} | {x['map_vrmse']:.3f} | 0 | 0 | {x['map_valid_frac']:.2f} |")
            for a in order:
                L.append(row(a, part))
                J[part][a] = dict(spec=A[a][part]["spec_rmse"], map=A[a][part]["map_rmse"], ci=A[a][part]["ci95_seedmean"], map_skill=A[a][part]["map_skill"])
        L += ["", "## Standard test set split by band membership (seed means)", "",
              "| model | non-band 145: spec | map | map skill | band 55: spec | map | map skill |", "|---|---|---|---|---|---|---|"]
        for a in order:
            x, y = A[a]["test_nonband"], A[a]["test_bandpart"]
            L.append(f"| {lab(a)} | {x['spec_rmse']:.4f} | {x['map_rmse']:.4f} | {x['map_skill']:+.3f} | {y['spec_rmse']:.4f} | {y['map_rmse']:.4f} | {y['map_skill']:+.3f} |")
        L += ["", "## Paired differences (same resampled cases; negative = first model better)", "",
              "| comparison | set | Δ spec RMSE [95%] | Δ map RMSE [95%] |", "|---|---|---|---|"]
        P = fin["paired"]
        for k in sorted(P, key=lambda s: (s.split("_minus_")[1], s)):
            a, rest = k.split("_minus_"); b, part = rest.rsplit("_", 1)
            if "__R" in a or "__R" in b:
                continue
            d = P[k]
            L.append(f"| {lab(a)} − {lab(b)} | {part} | {d['spec']['diff']:+.4f} [{d['spec']['lo']:+.4f}, {d['spec']['hi']:+.4f}] | {d['map']['diff']:+.4f} [{d['map']['lo']:+.4f}, {d['map']['hi']:+.4f}] |")
        rts = [a for a in A if "__R" in a]
        if rts:
            L += ["", "## Each route's own output (same trained network, one route through the detector)", "",
                  "| arm | route | test spec | test map | band spec | band map |", "|---|---|---|---|---|---|"]
            for a in sorted(rts):
                arm, r = a.split("__")
                L.append(f"| {lab(arm)} | {r} | {A[a]['test']['spec_rmse']:.4f} | {A[a]['test']['map_rmse']:.4f} | {A[a]['band']['spec_rmse']:.4f} | {A[a]['band']['map_rmse']:.4f} |")
            for arm in sorted(set(a.split("__")[0] for a in rts)):
                if arm in A:
                    L.append(f"| {lab(arm)} | combined | {A[arm]['test']['spec_rmse']:.4f} | {A[arm]['test']['map_rmse']:.4f} | {A[arm]['band']['spec_rmse']:.4f} | {A[arm]['band']['map_rmse']:.4f} |")
            pr = [k for k in P if "__R1_minus_" in k and k.split("__R1_minus_")[0] == k.split("__R1_minus_")[1].rsplit("_", 1)[0]]
            if pr:
                L += ["", "Fine route alone minus the combined output of the same network (positive = the combination is better):", "",
                      "| arm | set | Δ spec RMSE [95%] | Δ map RMSE [95%] |", "|---|---|---|---|"]
                for k in sorted(pr):
                    arm, part = k.split("__R1_minus_")[0], k.rsplit("_", 1)[1]
                    d = P[k]
                    L.append(f"| {lab(arm)} | {part} | {d['spec']['diff']:+.4f} [{d['spec']['lo']:+.4f}, {d['spec']['hi']:+.4f}] | {d['map']['diff']:+.4f} [{d['map']['lo']:+.4f}, {d['map']['hi']:+.4f}] |")
    # ---------------- multi-route internals
    mr = {a: ns for a, ns in fa.items() if runs[ns[0]].get("describe", {}).get("route_weights")}
    if mr:
        reg = runs[next(iter(mr.values()))[0]]["describe"]["region_nm"]
        L += ["", "## Learned route weights per frequency region (seed means; each column sums to 1 over routes)", "",
              "| arm | route | " + " | ".join(f"{x:.1f} nm" for x in reg) + " |", "|---|---|" + "---|" * len(reg)]
        for a, ns in mr.items():
            W = np.mean([runs[n]["describe"]["route_weights"] for n in ns], 0)
            for r in range(W.shape[0]):
                L.append(f"| {lab(a)} | R{r + 1} | " + " | ".join(f"{w:.3f}" for w in W[r]) + " |")
        L += ["", "## Gates, effective Lagrangians and consistency (seed means)", "",
              "| arm | gate mean R1 / R2 / R3 | gate max | δ (Kerr term) R1 / R2 / R3 | c(ω) rms R1 / R2 / R3 (rad/km) | consistency R1–R3, R2–R3 (mean over z) | DEL residual R1 / R2 / R3 (effective) | DEL residual (plain midpoint) |",
              "|---|---|---|---|---|---|---|---|"]
        for a, ns in mr.items():
            D = [runs[n]["describe"] for n in ns]
            g = [d["gates"] for d in D if d.get("gates")]
            gm = " / ".join(f"{x:.3f}" for x in np.mean(g, 0).mean(1)) if g else "off"
            gx = f"{np.max(g):.3f}" if g else "—"
            dl = " / ".join(f"{np.mean([d['dl'][r]['delta'] for d in D]):+.4f}" for r in range(3))
            cr = " / ".join(f"{np.mean([d['dl'][r]['c_rms_rad_per_km'] for d in D]):.2f}" for r in range(3))
            cz = np.mean([runs[n]["cons_vs_z"] for n in ns if "cons_vs_z" in runs[n]], 0)
            dp = [runs[n]["del_profile"] for n in ns if "del_profile" in runs[n]]
            de = " / ".join(f"{np.mean([p[r]['eff']['total'] for p in dp]):.3f}" for r in range(3)) if dp else "—"
            dq = " / ".join(f"{np.mean([p[r]['plain']['total'] for p in dp]):.3f}" for r in range(3)) if dp else "—"
            L.append(f"| {lab(a)} | {gm} | {gx} | {dl} | {cr} | {cz[:, 0].mean():.3f}, {cz[:, 1].mean():.3f} | {de} | {dq} |")
    sp = {a: ns for a, ns in fa.items() if runs[ns[0]].get("describe", {}).get("split_bounds")}
    if sp:
        L += ["", "## Shot splitting", "", "| arm | split boundaries (layer, z) | learned kick level (dB rel. field), per seed |", "|---|---|---|"]
        for a, ns in sp.items():
            d = runs[ns[0]]["describe"]
            L.append(f"| {lab(a)} | " + ", ".join(f"{b} ({z:.0f} m)" for b, z in zip(d["split_bounds"], d["split_z_m"])) + " | "
                     + "; ".join("(" + ", ".join(f"{k:.1f}" for k in runs[n]["describe"]["kick_db"]) + ")" for n in ns) + " |")
    one = {a: ns for a, ns in fa.items() if a not in mr}
    if one:
        L += ["", "## DEL residual of the single-route arms (relative, MI band, 10 val cases)", "", "| arm | DEL residual |", "|---|---|"]
        for a, ns in one.items():
            dp = [runs[n]["del_profile"][0]["plain"]["total"] for n in ns if "del_profile" in runs[n]]
            L.append(f"| {lab(a)} | {ms(dp, '{:.4f}')} |")
    open(os.path.join(OUT, "metrics_v5.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(OUT, "metrics_v5.json"), "w", encoding="utf-8"), indent=1)
    return J


# ------------------------------------------------------------------------------------ figures
def _grid(plt, n, ncol, w, h):
    """n panels in rows of ncol; returns (fig, axes shaped (1, n)) so callers index ax[0, j]."""
    ncol = min(ncol, n); nrow = int(math.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow + 0.5), sharey=True, squeeze=False)
    flat = ax.ravel()
    for a in flat[n:]:
        a.set_visible(False)
    return fig, flat[None, :n]


def figs(runs, refs, fin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "font.size": 9, "axes.titlesize": 10, "legend.frameon": False})
    fa = by_arm(runs)
    mr = [a for a in fa if runs[fa[a][0]].get("describe", {}).get("route_weights")]
    if mr:
        # ---- routes_weights.png
        fig, ax = _grid(plt, len(mr), 4, 4.3, 3.3)
        for j, a in enumerate(mr):
            ns = fa[a]; reg = np.asarray(runs[ns[0]]["describe"]["region_nm"])
            W = np.asarray([runs[n]["describe"]["route_weights"] for n in ns])
            for r in range(W.shape[1]):
                m = W[:, r].mean(0)
                ax[0, j].plot(reg, m, "o-", color=RC[r], lw=2, ms=5, label=RN[r])
                if len(ns) > 1:
                    ax[0, j].fill_between(reg, W[:, r].min(0), W[:, r].max(0), color=RC[r], alpha=0.15, lw=0)
            ax[0, j].axhline(0.909, color="#999", ls=":", lw=1); ax[0, j].axhline(0.045, color="#999", ls=":", lw=1)
            ax[0, j].set_title(f"{lab(a)} ({len(ns)} seed{'s' if len(ns) > 1 else ''})", fontsize=9); ax[0, j].set_xlabel("region centre (true wavelength, nm)")
            ax[0, j].set_ylim(0, 1)
        ax[0, 0].set_ylabel("output weight of the route"); ax[0, 0].legend(loc="center left", fontsize=7)
        fig.suptitle("Learned route weights per frequency region (dotted: initial 0.909 / 0.045; shading: range over seeds)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "routes_weights.png"), dpi=130); plt.close(fig)
        # ---- gates_vs_z.png
        ga = [a for a in mr if runs[fa[a][0]]["describe"].get("gates")]
        if ga:
            fig, ax = _grid(plt, len(ga), 3, 4.6, 3.2)
            for j, a in enumerate(ga):
                ns = fa[a]; z = runs[ns[0]]["describe"]["sync_z_m"]
                G = np.asarray([runs[n]["describe"]["gates"] for n in ns])
                for r in range(G.shape[1]):
                    ax[0, j].plot(z, G[:, r].mean(0), "o-", color=RC[r], lw=2, ms=4, label=RN[r])
                    if len(ns) > 1:
                        ax[0, j].fill_between(z, G[:, r].min(0), G[:, r].max(0), color=RC[r], alpha=0.15, lw=0)
                ax[0, j].set_title(f"{lab(a)} ({len(ns)} seed{'s' if len(ns) > 1 else ''})"); ax[0, j].set_xlabel("z of the sync point (m)")
            ax[0, 0].set_ylabel("gate g (0 = no communication, max 0.5)"); ax[0, 0].legend(fontsize=8)
            fig.suptitle("Communication gates along the fibre (initial value 0.0012)", fontsize=10)
            fig.tight_layout(); fig.savefig(os.path.join(OUT, "gates_vs_z.png"), dpi=130); plt.close(fig)
        # ---- consistency_vs_z.png
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        cols = {"b1": "#3a6ea5", "b2": "#c76b29", "d": "#7a9a3a", "e": "#8a5aa8", "b2k001": "#999999", "b2k1": "#333333", "b2300": "#c9a227", "b2m": "#2a9d8f"}
        nom = os.path.join(V5, "nominal_consistency.json")
        for p, ttl in enumerate(("R1 (fine) vs R3 (coarse)", "R2 (medium) vs R3 (coarse)")):
            if os.path.exists(nom):
                nz = json.load(open(nom, encoding="utf-8"))
                ax[p].semilogy(nz["z_m"], np.asarray(nz["cons"])[:, p], "--", color="#000", lw=1.5, label="untrained (nominal physics)")
            for a in mr:
                ns = [n for n in fa[a] if "cons_vs_z" in runs[n]]
                if not ns:
                    continue
                cz = np.mean([runs[n]["cons_vs_z"] for n in ns], 0)
                ax[p].semilogy(runs[ns[0]]["describe"]["sync_z_m"], cz[:, p], "o-", color=cols.get(a, "#555"), lw=2, ms=3, label=lab(a))
            ax[p].set_title(ttl); ax[p].set_xlabel("z of the sync point (m)")
        ax[0].set_ylabel("relative field mismatch in the MI band\n(shot-mean |ΔA|² / power, per bin)"); ax[1].legend(fontsize=8)
        fig.suptitle("Consistency residual between routes along the fibre (non-band val cases, before the gates act)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "consistency_vs_z.png"), dpi=130); plt.close(fig)
    # ---- del_per_route.png
    show = [a for a in ("a", "b1", "b2", "c", "d", "e") if a in fa and "del_profile" in runs[fa[a][0]]]
    if show:
        fig, ax = plt.subplots(1, len(show), figsize=(3.6 * len(show), 3.6), sharey=True, squeeze=False)
        for j, a in enumerate(show):
            ns = [n for n in fa[a] if "del_profile" in runs[n]]
            nr = len(runs[ns[0]]["del_profile"])
            for r in range(nr):
                z = runs[ns[0]]["del_profile"][r]["z_m"]
                e = np.nanmean([runs[n]["del_profile"][r]["eff"]["rel"] for n in ns], 0)
                pl = np.nanmean([runs[n]["del_profile"][r]["plain"]["rel"] for n in ns], 0)
                ax[0, j].semilogy(z, e, color=RC[r], lw=2, label=RN[r] if nr > 1 else "77 layers")
                if nr > 1 and a != "e":
                    ax[0, j].semilogy(z, pl, color=RC[r], lw=1, ls=":")
            ax[0, j].axvline(385 / 3, color="#999", lw=0.8, ls="--")
            ax[0, j].set_title(lab(a)); ax[0, j].set_xlabel("z (m)")
        ax[0, 0].set_ylabel("relative DEL residual per node (MI band)"); ax[0, 1 if len(show) > 1 else 0].legend(fontsize=7, loc="lower left")
        fig.suptitle("DEL residual per route along the fibre (solid: learned effective Lagrangian; dotted: plain midpoint; dashed line: branch start)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "del_per_route.png"), dpi=130); plt.close(fig)
    # ---- splitting.png
    sf = os.path.join(V5, "surprise_a.json")
    if os.path.exists(sf):
        s = json.load(open(sf, encoding="utf-8"))
        cn = fa.get("c", [])
        fig, ax = plt.subplots(1, 2 if cn else 1, figsize=(10 if cn else 5.5, 3.6), squeeze=False)
        ax[0, 0].semilogy(s["z_m"], s["rel_band"], "o-", color="#3a6ea5", lw=2, ms=3, label="MI band")
        ax[0, 0].semilogy(s["z_m"], s["rel_full"], "-", color="#999", lw=1.5, label="full field")
        for z in s["split_z_m"]:
            ax[0, 0].axvline(z, color="#c76b29", lw=1.5, ls="--")
        ax[0, 0].set_xlabel("z (m)"); ax[0, 0].set_ylabel("step-doubling surprise (relative difference)")
        ax[0, 0].set_title(f"Surprise of the from-scratch (a) model; splits at {', '.join(f'{z:.0f} m' for z in s['split_z_m'])}"); ax[0, 0].legend(fontsize=8)
        if cn:
            for i, n in enumerate(cn):
                hp = os.path.join(V5, "runs", n, "history.json")
                if os.path.exists(hp):
                    h = [x for x in json.load(open(hp, encoding="utf-8")) if "kick_db" in x]
                    st = [x["step"] for x in h]
                    for k in range(len(h[0]["kick_db"])):
                        ax[0, 1].plot(st, [x["kick_db"][k] for x in h], color=["#c76b29", "#7a9a3a"][k], lw=1.5, alpha=0.5 + 0.25 * (i == 0),
                                      label=f"split at {s['split_z_m'][k]:.0f} m" if i == 0 else None)
            ax[0, 1].axhline(-40, color="#999", ls=":", lw=1)
            ax[0, 1].set_xlabel("training step"); ax[0, 1].set_ylabel("learned kick level (dB relative to the field)")
            ax[0, 1].set_title(f"Model-error kick level during training ({len(cn)} seeds)"); ax[0, 1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "splitting.png"), dpi=130); plt.close(fig)
    # ---- learning curves on the selection set
    if fa:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        cols = {"a": "#333333", "b1": "#3a6ea5", "b2": "#c76b29", "c": "#7a9a3a", "d": "#8a5aa8", "e": "#c9a227"}
        for a in [x for x in ("a", "b1", "b2", "c", "d", "e") if x in fa]:
            H = []
            for n in fa[a]:
                hp = os.path.join(V5, "runs", n, "history.json")
                if os.path.exists(hp):
                    H.append(json.load(open(hp, encoding="utf-8")))
            if not H:
                continue
            m = min(len(h) for h in H)
            st = [x["step"] for x in H[0][:m]]
            for p, k in enumerate(("val_spec", "val_map")):
                for h in H:
                    ax[p].plot(st, [x[k] for x in h[:m]], color=cols[a], lw=0.7, alpha=0.55)
                ax[p].plot(st, np.median([[x[k] for x in h[:m]] for h in H], 0), color=cols[a], lw=2.2, label=lab(a))
        if refs:
            v = [refs[n]["val_nb"] for n in refs if arm_of(n) == "llt"]
            if v:
                ax[0].axhline(np.mean([x["spec_rmse"] for x in v]), color="#000", ls="--", lw=1, label="LLᵀ reference")
                ax[1].axhline(np.mean([x["map_rmse"] for x in v]), color="#000", ls="--", lw=1)
        ax[0].set_ylabel("spectrum RMSE (non-band val)"); ax[1].set_ylabel("map RMSE (non-band val)")
        ax[0].set_ylim(0.04, 0.14); ax[1].set_ylim(0.08, 0.13)
        for p in range(2):
            ax[p].set_xlabel("training step (300 warm-up steps: calibration only)")
        ax[0].legend(fontsize=7)
        fig.suptitle("From-scratch training curves on the selection set (thin: each seed; thick: median over seeds; 512 shots)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "training_curves_v5.png"), dpi=130); plt.close(fig)
    # ---- example maps (needs the final scoring)
    if fin:
        example_maps(runs, refs, fin, plt)


def example_maps(runs, refs, fin, plt):
    os.environ["MI_TEST_UNLOCK"] = "1"                      # after the single final scoring: only to draw 4 test cases
    import v5_common as C
    D = C.V5Data()
    te = D.arrays("test")
    A = fin["arms"]
    cand = [a for a in ("b1", "b2", "d", "e") if a in A]
    best = min(cand, key=lambda a: A[a]["test"]["map_rmse"] + A[a]["test"]["spec_rmse"]) if cand else None
    cols = [("data", None), ("LLᵀ reference", "llt_s0"), ("(a) single route", "a_s0")] + ([(lab(best), f"{best}_s0")] if best else [])
    isb = D.is_band[te["idx"]]
    rng = np.random.default_rng(3)
    cases = list(rng.choice(np.nonzero(~isb)[0], 2, replace=False)) + list(rng.choice(np.nonzero(isb)[0], 2, replace=False))
    P = {}
    for _, tag in cols[1:]:
        f = os.path.join(V5, "final", f"test_pred_{tag}.npz")
        if os.path.exists(f):
            P[tag] = np.load(f)["map"].astype(np.float32)
    cols = [c for c in cols if c[1] is None or c[1] in P]
    fig, ax = plt.subplots(len(cases), len(cols), figsize=(2.9 * len(cols), 2.9 * len(cases)), squeeze=False)
    wl = D.ds.corr_wl + 0.8
    ext = [wl.min(), wl.max(), wl.min(), wl.max()]
    for i, c in enumerate(cases):
        for j, (ttl, tag) in enumerate(cols):
            m = te["map"][c] if tag is None else P[tag][c]
            im = ax[i, j].imshow(2 * m - 1, vmin=-1, vmax=1, cmap="RdBu_r", origin="lower", extent=ext)
            ax[i, j].grid(False)
            sd = te["seeds"][c]
            t = ttl if tag is None else f"{ttl}\nRMSE {np.sqrt(((m - te['map'][c]) ** 2).mean()):.3f}"
            if tag is None:
                t = f"data, case {int(te['idx'][c])} ({'band' if isb[c] else 'non-band'})\nseeds {sd[0]:.2f}, {sd[1]:.2f} nm"
            ax[i, j].set_title(t, fontsize=8)
            if j:
                ax[i, j].set_yticklabels([])
            if i < len(cases) - 1:
                ax[i, j].set_xticklabels([])
    fig.colorbar(im, ax=ax, shrink=0.6, label="Pearson correlation")
    fig.suptitle("Correlation maps for 4 test cases (2 non-band, 2 band); axes: true wavelength (nm)", fontsize=10)
    fig.savefig(os.path.join(OUT, "example_maps_v5.png"), dpi=120, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    runs, refs, fin = load()
    tables(runs, refs, fin)
    figs(runs, refs, fin)
    print("analysis written:", len(runs), "runs,", len(refs), "reference nets, final:", bool(fin))
