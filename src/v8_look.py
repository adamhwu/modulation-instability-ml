"""v8: side-by-side harmonic maps (data, physics, physics -10 dB, LL^T) for the groups with the most
reliable measured harmonics; signed-pattern shift test."""
import os, sys, json, math
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
from v8_common import V8, OFF, HARM
from v8_diag import llt_fn, shift_diag

D = C.V5Data(); mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64)
wl = np.asarray(D.ds.corr_wl, dtype=np.float64) + 0.8
groups = C8.build_groups(D)
mem = {k: np.load(os.path.join(V8, f"members_n{k}.npz")) for k in ("+0", "-10")}
gid = mem["+0"]["gid"]; llt = llt_fn(D)
dj = json.load(open(os.path.join(V8, "diag.json"), encoding="utf-8"))
print("mean angles model:", {k: round(v, 2) for k, v in list(dj["delay_fit"]["model"]["mean_angle"].items())[:4]}, "model-10:", {k: round(v, 2) for k, v in list(dj["delay_fit"]["model-10"]["mean_angle"].items())[:4]})
w = np.array(dj["theta_weight"]["llt"])[:, 0]
pick = np.argsort(-w)[:3]
DS = np.arange(-4, 5)
sh = {s: np.zeros((len(DS), 3), dtype=complex) for s in ("model", "model-10", "llt")}
fits_all = {}
for gi, g in enumerate(groups):
    ph = g["seeds"][:, 2:4].astype(np.float64); sel = gid == gi
    maps = dict(data=C8.group_maps(D, g), model=mem["+0"]["map"][sel].astype(np.float64), **{"model-10": mem["-10"]["map"][sel].astype(np.float64)}, llt=llt(g["seeds"], g["idx"]))
    fit = {s: C8.harmonic_fit(ph, maps[s]) for s in maps}
    if gi in pick:
        fits_all[gi] = fit
    for s in sh:
        for h in (0, 1, 2):
            Zd = fit["data"][1][h]; Zm = fit[s][1][h]
            for i, d in enumerate(DS):
                Zs = shift_diag(Zm.real, int(d)) + 1j * shift_diag(Zm.imag, int(d))
                ok = OFF & np.isfinite(Zs.real)
                sh[s][i] += np.array([(Zd[ok] * np.conj(Zs[ok])).sum(), (np.abs(Zd[ok]) ** 2).sum(), (np.abs(Zs[ok]) ** 2).sum()])
for s in sh:
    c = np.abs(sh[s][:, 0]) / np.sqrt(sh[s][:, 1].real * sh[s][:, 2].real)
    print("signed-pattern coherence vs diagonal shift", s, " ".join(f"{d:+d}:{v:.3f}" for d, v in zip(DS, c)))
fig, axs = plt.subplots(len(pick) * 2, 5, figsize=(14, 5.4 * len(pick)), squeeze=False)
ext = [wl[0], wl[-1], wl[-1], wl[0]]
for r, gi in enumerate(pick):
    fit = fits_all[gi]; g = groups[gi]
    for rr, (ttl, fn) in enumerate((("phase-averaged map minus train mean", lambda f: f[0] - mu), ("Re of harmonic (1,0): response to cos(phi1)", lambda f: f[1][0].real))):
        vm = None
        for c, s in enumerate(("data", "llt", "model", "model-10")):
            X = fn(fit[s]); X = np.where(OFF, X, 0)
            if vm is None:
                vm = np.percentile(np.abs(X), 99.5)
            ax = axs[2 * r + rr, c]
            ax.imshow(X, cmap="RdBu_r", vmin=-vm, vmax=vm, extent=ext, interpolation="nearest")
            ax.set_title(f"{s}  [{ttl}]" if c == 0 else s + (f"  corr with data {C8.pcorr(X[OFF], np.where(OFF, fn(fit['data']), 0)[OFF]):+.2f}"), fontsize=8)
            ax.tick_params(labelsize=6)
        X = fn(fit["model-10"]); X = np.where(OFF, X, 0); v2 = np.percentile(np.abs(X), 99.5)
        ax = axs[2 * r + rr, 4]; ax.imshow(X, cmap="RdBu_r", vmin=-v2, vmax=v2, extent=ext, interpolation="nearest"); ax.set_title("model-10, own colour scale", fontsize=8); ax.tick_params(labelsize=6)
    axs[2 * r, 0].set_ylabel(f"seeds {g['anchor'][0]:.2f} / {g['anchor'][1]:.2f} nm", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(V8, "harmonic_maps.png"), dpi=110); plt.close(fig)
print("idlers (nm) of picked groups:", [[round(1 / (2 / 1556.8 - 1 / l), 2) for l in groups[gi]["anchor"]] for gi in pick])
