"""v7 S1: idler phase-flip diagnostic and input-condition scan of the frozen BASE (no training).

    python src/v7_s1.py
Writes results_v7/s1_flip.json, s1_scan.json, input_condition.json, phase_flip_fit.png, scan_results.png.
Resumable: finished scan settings are kept in s1_scan.json.
"""
import os, sys, json, math, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
from v7_common import V7, DEV, NOMINAL

PI = math.pi
SCREEN = dict(shots=512, n_val=30)
CHIRP = 0.663                                          # sqrt(1 + C^2) = 1.2: pulse 20% longer


def key(c):
    return json.dumps({k: round(float(v), 4) for k, v in sorted(c.items())})


def main():
    t0 = time.time()
    D = C.V5Data()
    va = D.torch("val_nb")
    mean = D.train_mean("train")
    model = C7.build_v7(D); model.eval()
    pf = lambda sd, ix, shots, ns: C7.predict(model, sd, ix, shots, ns)

    # ------------------------------------------------------------ 1. phase-flip diagnostic
    groups = C7.build_groups(D)
    print(f"groups: {len(groups)} with {[len(g['idx']) for g in groups][:8]}... members", flush=True)
    fpath = os.path.join(V7, "s1_flip.json")
    model.icond = dict(NOMINAL)
    mr = C7.model_groups(pf, groups, 512)
    fits = C7.flip_fit(groups, mr)
    summ = C7.flip_summary(fits)
    C.jdump(dict(summary=summ, fits=fits, anchors=[g["anchor"] for g in groups], n_groups=len(groups)), fpath)
    print("flip summary", json.dumps(summ), flush=True)
    plot_flip(groups, mr, fits, summ)
    est = []
    if summ["s"]["concentration"] > 0.5 and summ["s"]["r2_data"] > 0.1:        # a usable sum-phase dependence: offset = shift / 2 (mod pi)
        e = (-summ["s"]["shift"] / 2) % PI
        est = [e, e + PI]

    # ------------------------------------------------------------ 2. scan
    spath = os.path.join(V7, "s1_scan.json")
    scan = json.load(open(spath, encoding="utf-8")) if os.path.exists(spath) else {}

    def run(c, factor, shots=SCREEN["shots"], n_val=SCREEN["n_val"], tag="screen"):
        k = tag + "|" + key(c)
        if k not in scan:
            model.icond = dict(NOMINAL, **c)
            met, _ = C7.structure_metrics(pf, va, groups, mean, shots=shots, n_val=n_val)
            scan[k] = dict(cond=dict(NOMINAL, **c), factor=factor, tag=tag, met=met)
            C.jdump(scan, spath)
            print(f"[{tag}] {factor:9s} {json.dumps({kk: vv for kk, vv in c.items()})} skill {met['map_skill']:+.4f} spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} "
                  f"case_std {met['case_std']:.4f} phase {met['phase_sens']:.4f} flip {met['flip_ratio']:.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        return scan[k]

    nom = run({}, "nominal")
    singles = {"phi": [], "tau": [], "dur": [], "chirp": [], "pump": [], "seedlam": []}
    for sgn in (1.0, -1.0):
        for kq in range(8):
            if sgn == 1.0 and kq == 0:
                continue
            singles["phi"].append(dict(phi_off=kq * PI / 4, phi_sign=sgn))
    for e in est:
        if min(abs(e - kq * PI / 4) for kq in range(9)) > 0.1:
            singles["phi"].append(dict(phi_off=float(e), phi_sign=1.0))
    singles["tau"] = [dict(tau=x) for x in (-4.0, -2.0, 2.0, 4.0)]
    singles["dur"] = [dict(dur=x) for x in (0.75, 1.5)]
    singles["chirp"] = [dict(chirp=x) for x in (-CHIRP, CHIRP)]
    singles["pump"] = [dict(dlam_pump=x) for x in (-0.4, -0.2, 0.2, 0.4)]
    singles["seedlam"] = [dict(dlam_seed=x) for x in (-0.2, 0.2)]
    infl = {}
    for f, lst in singles.items():
        sk = [nom["met"]["map_skill"]] + [run(c, f)["met"]["map_skill"] for c in lst]
        infl[f] = float(max(sk) - min(sk))
    top2 = sorted(infl, key=lambda f: -infl[f])[:2]
    print("influence (range of val map skill):", json.dumps(infl), "-> joint grid over", top2, flush=True)
    best_phi = max([dict(phi_off=0.0, phi_sign=1.0)] + singles["phi"], key=lambda c: run(c, "phi")["met"]["map_skill"])
    lv = dict(phi=[dict(phi_off=(best_phi["phi_off"] + d) % (2 * PI), phi_sign=best_phi["phi_sign"]) for d in (-PI / 2, -PI / 4, 0.0, PI / 4, PI / 2)],
              tau=[dict(tau=x) for x in (-4.0, -2.0, 0.0, 2.0, 4.0)], dur=[dict(dur=x) for x in (0.75, 0.875, 1.0, 1.25, 1.5)],
              chirp=[dict(chirp=x) for x in (-2 * CHIRP, -CHIRP, 0.0, CHIRP, 2 * CHIRP)], pump=[dict(dlam_pump=x) for x in (-0.4, -0.2, 0.0, 0.2, 0.4)],
              seedlam=[dict(dlam_seed=x) for x in (-0.2, -0.1, 0.0, 0.1, 0.2)])
    for ca in lv[top2[0]]:
        for cb in lv[top2[1]]:
            run(dict(ca, **cb), "joint:" + "+".join(top2))
    # ------------------------------------------------------------ 3. confirm the top 5 on all 70 cases, 1,024 shots
    scr = [v for v in scan.values() if v["tag"] == "screen"]
    top5 = sorted(scr, key=lambda v: -v["met"]["map_skill"])[:5]
    nomc = run({}, "nominal", shots=1024, n_val=None, tag="confirm")
    conf = [run({k: v for k, v in t["cond"].items() if v != NOMINAL[k]}, t["factor"], shots=1024, n_val=None, tag="confirm") for t in top5]
    best = max(conf, key=lambda v: v["met"]["map_skill"])
    gain = best["met"]["map_skill"] - nomc["met"]["map_skill"]
    use = gain >= 0.01
    dec = dict(cond=best["cond"] if use else dict(NOMINAL), gain_val_map_skill=gain, adopted=bool(use), best_candidate=best["cond"],
               nominal_confirm=nomc["met"], best_confirm=best["met"], influence=infl, joint=top2, phase_estimates=est)
    C.jdump(dec, C7.COND_FILE)
    print(f"DECISION: best candidate {json.dumps(best['cond'])} gain {gain:+.4f} -> {'ADOPTED' if use else 'nominal kept'}", flush=True)
    plot_scan(scan, infl, top2, dec)
    print(f"S1 done in {(time.time() - t0) / 60:.1f} min", flush=True)


def plot_flip(groups, mr, fits, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 9, "legend.frameon": False})
    order = np.argsort([-f["data_d"]["b"] for f in fits])[:4]
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.6))
    xx = np.linspace(-2 * PI, 2 * PI, 200)
    for q, gi in enumerate(order):
        g, f = groups[gi], fits[gi]
        i, j = g["pix"]
        x = g["seeds"][:, 3] - g["seeds"][:, 2]
        a = ax[0, q]
        a.plot(x, g["r"][:, i, j], "o", color="#333", ms=3, label="data")
        a.plot(x, mr[gi][:, i, j], "o", color="#c76b29", ms=3, label="BASE model")
        for src, col in (("data_d", "#333"), ("model_d", "#c76b29")):
            a.plot(xx, f[src]["a"] + f[src]["b"] * np.cos(xx - f[src]["c"]), color=col, lw=1.5)
        a.set_title(f"seeds {g['anchor'][0]:.2f}, {g['anchor'][1]:.2f} nm; idlers {g['idler_nm'][0]:.2f}, {g['idler_nm'][1]:.2f} nm\n"
                    f"b data {f['data_d']['b']:.2f}, model {f['model_d']['b']:.2f}", fontsize=8)
        a.set_xlabel("Δφ = φ2 − φ1 (rad)"); a.set_ylim(-1, 1)
    ax[0, 0].set_ylabel("correlation at the idler-pair pixel"); ax[0, 0].legend(fontsize=8)
    bd = [f["data_d"]["b"] for f in fits]; bm = [f["model_d"]["b"] for f in fits]
    ax[1, 0].plot(bd, bm, "o", color="#3a6ea5", ms=4); lim = max(max(bd), max(bm)) * 1.05
    ax[1, 0].plot([0, lim], [0, lim], color="#999", lw=1, ls="--"); ax[1, 0].set_xlabel("flip amplitude b, data"); ax[1, 0].set_ylabel("flip amplitude b, BASE model")
    ax[1, 0].set_title(f"amplitude: median ratio {summ['d']['ratio']:.2f}", fontsize=9)
    dc = np.angle(np.exp(1j * np.array([f["model_d"]["c"] - f["data_d"]["c"] for f in fits])))
    ax[1, 1].hist(dc, bins=np.linspace(-PI, PI, 17), color="#3a6ea5"); ax[1, 1].set_xlabel("phase shift c_model − c_data (rad)"); ax[1, 1].set_ylabel("groups")
    ax[1, 1].set_title(f"Δφ fit: mean shift {summ['d']['shift']:+.2f} rad, concentration {summ['d']['concentration']:.2f}", fontsize=9)
    r2d = [f["data_d"]["r2"] for f in fits]; r2s = [f["data_s"]["r2"] for f in fits]
    ax[1, 2].plot(r2d, r2s, "o", color="#333", ms=4, label="data"); ax[1, 2].plot([f["model_d"]["r2"] for f in fits], [f["model_s"]["r2"] for f in fits], "o", color="#c76b29", ms=4, label="BASE model")
    ax[1, 2].plot([0, 1], [0, 1], color="#999", lw=1, ls="--"); ax[1, 2].set_xlabel("R² of the fit against φ2 − φ1"); ax[1, 2].set_ylabel("R² of the fit against φ1 + φ2"); ax[1, 2].legend(fontsize=8)
    ax[1, 2].set_title("which phase combination drives the idler-pair correlation", fontsize=9)
    ax[1, 3].hist([f["data_peak_dist"] for f in fits], bins=np.arange(0, 60, 4), color="#333", alpha=0.6, label="data")
    ax[1, 3].hist([f["model_peak_dist"] for f in fits], bins=np.arange(0, 60, 4), color="#c76b29", alpha=0.6, label="BASE model")
    ax[1, 3].set_xlabel("distance of the strongest phase-dependent pixel\nfrom the idler-pair pixel (pixels)"); ax[1, 3].set_ylabel("groups"); ax[1, 3].legend(fontsize=8)
    fig.suptitle(f"Idler phase-flip diagnostic: {len(groups)} groups of training-pool cases with both seeds within 0.1 nm (top: the 4 groups with the largest data amplitude)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(V7, "phase_flip_fit.png"), dpi=120); plt.close(fig)


def plot_scan(scan, infl, top2, dec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 9, "legend.frameon": False})
    scr = [v for v in scan.values() if v["tag"] == "screen"]
    nom = [v for v in scr if v["factor"] == "nominal"][0]["met"]
    facs = [("phi", "phi_off", "seed–pump phase offset (rad)"), ("tau", "tau", "seed–pump delay (ps)"), ("dur", "dur", "seed duration factor"),
            ("chirp", "chirp", "seed chirp C"), ("pump", "dlam_pump", "pump wavelength offset (nm)"), ("seedlam", "dlam_seed", "seed wavelength offset (nm)")]
    rows = [("map_skill", "val map skill"), ("case_std", "case-to-case std"), ("phase_sens", "phase sensitivity"), ("flip_ratio", "flip amplitude ratio")]
    fig, ax = plt.subplots(len(rows), len(facs), figsize=(3.1 * len(facs), 2.3 * len(rows)), squeeze=False, sharey="row")
    for j, (f, kx, xl) in enumerate(facs):
        pts = [v for v in scr if v["factor"] == f]
        for i, (km, yl) in enumerate(rows):
            a = ax[i, j]
            if f == "phi":
                for sg, col, lb in ((1.0, "#3a6ea5", "phase as given"), (-1.0, "#c76b29", "phase sign flipped")):
                    pp = sorted([(v["cond"][kx], v["met"][km]) for v in pts if v["cond"]["phi_sign"] == sg] + ([(0.0, nom[km])] if sg == 1.0 else []))
                    a.plot([p[0] for p in pp], [p[1] for p in pp], "o-", color=col, ms=3, lw=1.5, label=lb)
                if i == 0:
                    a.legend(fontsize=7)
            else:
                pp = sorted([(v["cond"][kx], v["met"][km]) for v in pts] + [(C7.NOMINAL[kx], nom[km])])
                a.plot([p[0] for p in pp], [p[1] for p in pp], "o-", color="#3a6ea5", ms=3, lw=1.5)
            a.axhline(nom[km], color="#999", ls=":", lw=1)
            if km == "case_std":
                a.axhline(0.075, color="#7a9a3a", ls="--", lw=1)
            if km == "phase_sens":
                a.axhline(0.072, color="#7a9a3a", ls="--", lw=1)
            if j == 0:
                a.set_ylabel(yl)
            if i == len(rows) - 1:
                a.set_xlabel(xl)
    fig.suptitle(f"S1 input-condition scan of the frozen BASE (30 val cases, 512 shots; dotted: nominal; dashed green: data target). "
                 f"Best candidate gain in val map skill at 70 cases / 1,024 shots: {dec['gain_val_map_skill']:+.4f} ({'adopted' if dec['adopted'] else 'nominal kept'})", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(V7, "scan_results.png"), dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
