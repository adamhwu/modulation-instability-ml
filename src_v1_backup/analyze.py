"""Collect metrics, make plots: loss curves, maps/spectra for 4 val cases, learned params."""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Dataset
from physics import bspline_basis, PhysConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
INK, INK2, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FIXED = {"data": INK, "nominal": INK2, "mean_predictor": MUTED, "mlp_n3000": "#86b6ef", "mlp_n20000": "#184f95", "ABC": SLOTS[3], "mlp": SLOTS[0], "A": SLOTS[1], "B": SLOTS[2], "C_lam0": SLOTS[6],
         "C_lam0.1": SLOTS[4], "C_lam1": SLOTS[7], "B_half": SLOTS[5], "B_del0.1": SLOTS[3], "B_del1": SLOTS[3]}
DIV = LinearSegmentedColormap.from_list("div", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8f1f1e"])
ORDER = ["mean_predictor", "nominal", "mlp", "mlp_n3000", "mlp_n20000", "A", "B", "B_half", "C_lam0", "C_lam0.1",
         "C_lam1", "B_del0.1", "B_del1", "ABC"]
MAP_MODELS = ["mean_predictor", "nominal", "mlp", "A", "B", "C_lam0", "C_lam0.1", "C_lam1", "ABC"]  # columns in map figure
VAL_CASES = [0, 25, 50, 75]

plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})


def color(name):
    if name in FIXED:
        return FIXED[name]
    return SLOTS[hash(name) % len(SLOTS)]


def collect():
    rows = {}
    for p in glob.glob(os.path.join(RES, "*", "final.json")):
        f = json.load(open(p))
        rows[f["name"]] = {k: f.get(k) for k in ("variant", "val_spec_rmse", "val_map_rmse", "test_spec_rmse",
                                                   "test_map_rmse", "steps", "best_step", "train_minutes",
                                                   "del_lambda", "n_train", "final_shots")}
    names = [n for n in ORDER if n in rows] + sorted(n for n in rows if n not in ORDER)
    return {n: rows[n] for n in names}


def write_table(rows, floor=None):
    lines = ["| model | val spec RMSE | val map RMSE | val sum | test spec RMSE | test map RMSE | steps | train min |",
             "|---|---|---|---|---|---|---|---|"]
    for n, r in rows.items():
        s = (r["val_spec_rmse"] or 0) + (r["val_map_rmse"] or 0)
        lines.append(f"| {n} | {r['val_spec_rmse']:.4f} | {r['val_map_rmse']:.4f} | {s:.4f} | "
                     f"{r['test_spec_rmse']:.4f} | {r['test_map_rmse']:.4f} | {r.get('steps') or '-'} | "
                     f"{(r.get('train_minutes') or 0):.0f} |")
    if floor:
        lines.append("")
        lines.append(f"Map sampling-noise floor (perfect stochastic model, 1024 shots vs 1000-shot data): "
                     f"~{floor['floor_physics']:.4f}; for a deterministic predictor of the true mean map: "
                     f"~{floor['floor_deterministic']:.4f}.")
    txt = "\n".join(lines)
    open(os.path.join(RES, "metrics.md"), "w").write(txt + "\n")
    return txt


def data_floor(ds):
    """Sampling error of the 1000-shot data maps on the [0,1] scale: se(r) ~ (1-r^2)/sqrt(n-1), /2."""
    r = 2 * ds.splits["val"]["map"] - 1
    off = ~np.eye(r.shape[1], dtype=bool)
    se = (1 - r[:, off] ** 2) / np.sqrt(999) / 2
    det = float(np.sqrt((se ** 2).mean() * off.sum() / off.size))      # diagonal has zero error
    return dict(data_map_floor=det, stochastic_model_floor_1024=float(np.hypot(det, det * np.sqrt(999 / 1023))))


def noise_floor():
    """Two independent 1024-shot evaluations of the best physics model."""
    p = os.path.join(RES, "noise_floor.json")
    if os.path.exists(p):
        return json.load(open(p))
    import torch
    from physics import MIModel
    from train import evaluate, DEV
    best = os.path.join(RES, "checkpoints", "A_best.pt")
    if not os.path.exists(best):
        return None
    ds = Dataset()
    va = ds.torch_split("val", DEV)
    cfg_d = json.load(open(os.path.join(RES, "A", "config.json")))["cfg"]
    m = MIModel(PhysConfig(**cfg_d), ds.wl, "A", DEV)
    m.load_state_dict(torch.load(best, map_location=DEV, weights_only=False)["model"])
    e1 = evaluate(m, va, n_shots=1024, seed=2024, keep=True)
    e2 = evaluate(m, va, n_shots=1024, seed=3033, keep=True)
    d = np.sqrt(((e1["pred_map"] - e2["pred_map"]) ** 2).mean())
    sig_m = d / np.sqrt(2)
    sig_d = sig_m * np.sqrt(1024 / 1000)
    out = dict(rmse_between_draws=float(d), sigma_model_1024=float(sig_m), sigma_data_1000=float(sig_d),
               floor_physics=float(np.hypot(sig_m, sig_d)), floor_deterministic=float(sig_d),
               spec_rel_between_draws=float(np.sqrt(((e1["pred_spec"] - e2["pred_spec"]) ** 2).mean())))
    json.dump(out, open(p, "w"), indent=1)
    return out


def loss_curves(rows):
    runs = [n for n in rows if os.path.exists(os.path.join(RES, n, "history.json"))]
    if os.path.exists(os.path.join(RES, "A_attempt1", "history.json")):
        runs = ["A_attempt1"] + runs
    has_mlp = "mlp" in rows
    n = len(runs) + has_mlp
    if n == 0:
        return
    cols = min(3, n)
    nr = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(4.2 * cols, 3.0 * nr), squeeze=False)
    for ax, name in zip(axes.flat, runs):
        h = json.load(open(os.path.join(RES, name, "history.json")))
        t = [r["t_min"] for r in h]
        ax.plot(t, [r["train_spec"] for r in h], color=SLOTS[1], lw=1.2, alpha=0.6, label="train spectrum")
        ax.plot(t, [r["train_map"] for r in h], color=SLOTS[0], lw=1.2, alpha=0.6, label="train map")
        ax.plot(t, [r["val_spec"] for r in h], color=SLOTS[1], label="val spectrum")
        ax.plot(t, [r["val_map"] for r in h], color=SLOTS[0], label="val map")
        f = json.load(open(os.path.join(RES, name, "final.json"))) if os.path.exists(
            os.path.join(RES, name, "final.json")) else {}
        for s in f.get("stage_log", [])[1:]:
            ax.axvline(s["elapsed"] / 60, color=MUTED, ls="--", lw=0.8)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("training time (min)")
        ax.set_ylabel("RMSE")
        ax.set_yscale("log")
    if has_mlp:
        ax = axes.flat[len(runs)]
        f = json.load(open(os.path.join(RES, "mlp", "final.json")))
        for key, c, lab in (("hist_spec", SLOTS[1], "spectrum"), ("hist_map", SLOTS[0], "map")):
            e = [r["epoch"] for r in f[key]]
            ax.plot(e, [r["train"] for r in f[key]], color=c, lw=1.2, alpha=0.6, label=f"train {lab}")
            ax.plot(e, [r["val"] for r in f[key]], color=c, label=f"val {lab}")
        ax.set_title("mlp (5-layer)", loc="left", fontsize=10)
        ax.set_xlabel("epoch"); ax.set_ylabel("RMSE"); ax.set_yscale("log")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "loss_curves.png"), dpi=130)
    plt.close(fig)


def maps_and_spectra(rows, ds):
    va = ds.splits["val"]
    models = [n for n in rows if os.path.exists(os.path.join(RES, n, "predictions.npz"))]
    preds = {n: np.load(os.path.join(RES, n, "predictions.npz")) for n in models}
    models = [n for n in MAP_MODELS if n in models] + [n for n in models if n.startswith("B") and n not in MAP_MODELS]
    cols = ["data"] + models
    fig, axes = plt.subplots(len(VAL_CASES), len(cols), figsize=(1.9 * len(cols), 1.9 * len(VAL_CASES) + 0.4),
                             squeeze=False)
    wl = ds.corr_wl
    ext = [wl[0], wl[-1], wl[-1], wl[0]]
    for i, c in enumerate(VAL_CASES):
        for j, n in enumerate(cols):
            ax = axes[i, j]
            m = va["map"][c] if n == "data" else preds[n]["val_map"][c]
            im = ax.imshow(m, cmap=DIV, vmin=0, vmax=1, extent=ext)
            ax.grid(False)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(n if n == "data" else n, fontsize=8)
            if j == 0:
                s = va["seeds"][c]
                ax.set_ylabel(f"val #{c}\nλ={s[0]:.1f},{s[1]:.1f}", fontsize=7)
            if n != "data":
                e = np.sqrt(((m - va["map"][c]) ** 2).mean())
                ax.text(0.03, 0.04, f"{e:.3f}", transform=ax.transAxes, fontsize=7, color=INK,
                        bbox=dict(facecolor=SURF, edgecolor="none", pad=1, alpha=0.8))
    cb = fig.colorbar(im, ax=axes, shrink=0.6, location="right")
    cb.set_label("Pearson (r+1)/2   (0.5 = uncorrelated)")
    fig.suptitle("Predicted vs measured correlation maps, 4 val cases (number = map RMSE)", x=0.01, ha="left")
    fig.savefig(os.path.join(RES, "maps_val.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(VAL_CASES), figsize=(3.6 * len(VAL_CASES), 2.8), squeeze=False)
    for i, c in enumerate(VAL_CASES):
        ax = axes[0, i]
        ax.plot(ds.wl, va["spec"][c], color=INK, lw=2.5, label="data")
        for n in models:
            ax.plot(ds.wl, preds[n]["val_spec"][c], color=color(n), lw=1.4, label=n)
        ax.set_title(f"val #{c}", loc="left", fontsize=9)
        ax.set_xlabel("wavelength (nm)")
    axes[0, 0].set_ylabel("mean spectrum (norm.)")
    axes[0, -1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "spectra_val.png"), dpi=130)
    plt.close(fig)


def params_plot(rows, ds):
    runs = [n for n in rows if os.path.exists(os.path.join(RES, n, "learned_params.json"))]
    if not runs:
        return
    cfg = PhysConfig()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    z = (np.arange(cfg.n_layers) + 0.5) * cfg.L / cfg.n_layers * 1000
    for n in runs:
        p = json.load(open(os.path.join(RES, n, "learned_params.json")))
        g = np.array(p["gamma_eff_z"])
        zz = (np.arange(len(g)) + 0.5) * cfg.L / len(g) * 1000
        axes[0, 0].plot(zz, g, color=color(n), label=f"{n} (γP0={p['gP0']:.1f})")
        nps = np.array(p["noise_psd_db"])
        f = np.fft.fftfreq(len(nps), d=cfg.T / len(nps))
        lam = 299792.458 / (299792.458 / cfg.lam0 - f)
        o = np.argsort(lam)
        tot_db = 10 * np.log10(np.mean(10 ** (nps / 10)))   # mean_t |n|^2 / P0 = mean_k psd_k
        axes[0, 1].plot(lam[o], nps[o], color=color(n), label=f"{n} (total {tot_db:.1f} dB of P0)")
        nk = len(p["gain_coef"])
        idx = np.linspace(0, cfg.n_cases_total - 1, 400)
        Bg = bspline_basis(idx, nk, 0, cfg.n_cases_total)
        axes[1, 0].plot(idx, Bg @ np.array(p["gain_coef"]), color=color(n), label=n)
        dc = np.array(p["disp_corr"])
        Bz = bspline_basis(np.linspace(0, cfg.L, 100), dc.shape[0], 0, cfg.L)
        axes[1, 1].plot(np.linspace(0, cfg.L, 100) * 1000, (Bz @ dc)[:, 0], color=color(n), label=f"{n} m=2")
        axes[1, 1].plot(np.linspace(0, cfg.L, 100) * 1000, (Bz @ dc)[:, 1], color=color(n), ls="--", lw=1.2,
                        label=f"{n} m=3")
    zn = np.linspace(0, cfg.L, 100)
    al = cfg.loss_db / 10 * np.log(10) / cfg.L
    axes[0, 0].plot(zn * 1000, cfg.gP0_init * np.exp(-al * zn), color=MUTED, ls=":", label="nominal")
    axes[0, 0].set_title("γ_eff(z)·P0 (1/km)", loc="left"); axes[0, 0].set_xlabel("z (m)")
    axes[0, 1].set_title("input noise PSD per frequency bin (dB, ortho-FFT units)", loc="left")
    axes[0, 1].set_xlabel("wavelength (nm)"); axes[0, 1].set_xlim(1540, 1575)
    # data total power vs case index, train cases
    tr = ds.splits["train"]
    tot = np.log(tr["spec"].sum(1))
    axes[1, 0].scatter(tr["idx"], tot - tot.mean(), s=6, color=MUTED, label="data log total power (centred)")
    axes[1, 0].set_title("per-case log gain drift", loc="left"); axes[1, 0].set_xlabel("case index")
    axes[1, 1].set_title("dispersion correction (rel. to β2 phase at band edge)", loc="left")
    axes[1, 1].set_xlabel("z (m)")
    for ax in axes.flat:
        ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "learned_params.png"), dpi=130)
    plt.close(fig)


def main():
    ds = Dataset()
    rows = collect()
    floor = None
    try:
        floor = noise_floor()
    except Exception as e:
        print("noise floor failed:", e)
    dfl = data_floor(ds)
    print("data-based map floor:", dfl)
    post = json.load(open(os.path.join(RES, "posthoc.json"))) if os.path.exists(os.path.join(RES, "posthoc.json")) else None
    json.dump(dict(models=rows, noise_floor=floor, data_floor=dfl, posthoc=post),
              open(os.path.join(RES, "metrics.json"), "w"), indent=1)
    print(write_table(rows, floor))
    loss_curves(rows)
    maps_and_spectra(rows, ds)
    params_plot(rows, ds)


if __name__ == "__main__":
    main()
