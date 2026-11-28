"""v8: the diagonal fringes of the measured seed-specific structure.
Diagonal profile P(k) = mean_i X[i, i+k] of X = phase-averaged map - train mean; how does it depend
on the seed wavelengths?  LL^T (noise-free interpolator of the data) is swept over one seed; the data
groups and the physics model (-10 dB) are shown for comparison."""
import os, sys, json, math
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
from v8_common import V8, OFF
from v8_diag import llt_fn

D = C.V5Data(); mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64)
wl = np.asarray(D.ds.corr_wl, dtype=np.float64) + 0.8
dpx = abs(wl[1] - wl[0]); print("pixel (nm)", round(dpx, 4), "axis", wl[0].round(2), wl[-1].round(2))
llt = llt_fn(D)
K = np.arange(1, 60)

def prof(X):
    return np.array([np.mean(np.diagonal(X, k)) for k in K])

def frac_diag(X):
    """Share of the off-diagonal variance of X explained by a function of (i - j) alone."""
    Y = np.zeros_like(X)
    for k in range(-81, 82):
        i = np.arange(max(0, -k), min(82, 82 - k)); Y[i, i + k] = np.mean(np.diagonal(X, k))
    return float((Y[OFF] ** 2).sum() / (X[OFF] ** 2).sum())

NG = 8; ph = 2 * np.pi * np.arange(NG) / NG; P1, P2 = np.meshgrid(ph, ph, indexing="ij")
def llt_avg(l1, l2):
    s = np.stack([np.full(NG * NG, l1), np.full(NG * NG, l2), P1.ravel(), P2.ravel()], 1)
    return llt(s, np.full(NG * NG, 30000.0)).astype(np.float64).mean(0) - mu

# sweep seed 1 with seed 2 far away, and seed 2 with seed 1 fixed at 1554.1
lams = np.round(np.arange(1551.4, 1555.51, 0.1), 2)
sweeps = {}
for name, fn in (("seed 1 swept, seed 2 = 1551.5", lambda l: llt_avg(l, 1551.5)), ("seed 1 swept, seed 2 = 1555.4", lambda l: llt_avg(l, 1555.4)), ("seed 2 swept, seed 1 = 1554.1", lambda l: llt_avg(1554.1, l))):
    Ps = []; fr = []
    for l in lams:
        X = fn(l); Ps.append(prof(X)); fr.append(frac_diag(X))
    sweeps[name] = (np.array(Ps), np.array(fr))
    print(name, "| share of variance that is a function of pixel difference only: median", round(float(np.median(fr)), 2))
# data groups and model
groups = C8.build_groups(D)
mem = np.load(os.path.join(V8, "members_n-10.npz")); gid = mem["gid"]
rows = []
for gi, g in enumerate(groups):
    Xd = C8.group_maps(D, g).astype(np.float64).mean(0) - mu
    Xm = mem["map"][gid == gi].astype(np.float64).mean(0) - mu
    pd_, pm_ = prof(Xd), prof(Xm)
    # dominant period of the data profile over k = 5..59 (zero-padded FFT)
    sig = pd_[4:] - pd_[4:].mean(); F = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), 1024)); f = np.fft.rfftfreq(1024)
    kpk = 1 / f[1 + np.argmax(F[1:])]
    rows.append([g["anchor"][0], g["anchor"][1], kpk * dpx, frac_diag(Xd), frac_diag(Xm), C8.pcorr(pd_[4:], pm_[4:])])
rows = np.array(rows)
print("data groups: share of the wavelength-only part that depends on pixel difference only: median", round(float(np.median(rows[:, 3])), 2), "| physics -10 dB:", round(float(np.median(rows[:, 4])), 2))
print("dominant fringe period of the data profile (nm): median", round(float(np.median(rows[:, 2])), 2), "IQR", np.percentile(rows[:, 2], [25, 75]).round(2))
det = 1556.8 - rows[:, :2]                 # seed detunings (nm)
for nm, x in (("detuning seed 1", det[:, 0]), ("detuning seed 2", det[:, 1]), ("smaller detuning", det.min(1)), ("larger detuning", det.max(1)), ("seed separation", np.abs(det[:, 0] - det[:, 1]))):
    print(f"  corr(period, {nm}) = {np.corrcoef(rows[:, 2], x)[0, 1]:+.2f}")
print("corr of diagonal profiles data vs physics -10 dB: median", round(float(np.median(rows[:, 5])), 2))
fig, axs = plt.subplots(1, 4, figsize=(16, 3.9))
for ax, (name, (Ps, fr)) in zip(axs[:3], sweeps.items()):
    v = np.percentile(np.abs(Ps), 99)
    ax.imshow(Ps.T, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, extent=[lams[0], lams[-1], K[-1] * dpx, K[0] * dpx])
    ax.set_xlabel("swept seed wavelength (nm)", fontsize=8); ax.set_ylabel("wavelength difference between the two pixels (nm)", fontsize=8)
    ax.set_title("LLᵀ: " + name, fontsize=9, loc="left"); ax.tick_params(labelsize=7)
    dl = 1556.8 - lams
    for mlt, ls in ((1, "-"), (0.5, "--")):
        ax.plot(lams, dl * mlt, color="k", lw=0.8, ls=ls)
ax = axs[3]
ax.scatter(det.min(1), rows[:, 2], s=14, color="#3b6fb6"); ax.set_xlabel("detuning of the seed nearer the pump (nm)", fontsize=8); ax.set_ylabel("dominant fringe period, measured (nm)", fontsize=8)
ax.set_title("60 measured groups", fontsize=9, loc="left"); ax.tick_params(labelsize=7); ax.grid(color="#e5e7eb", lw=0.6)
fig.suptitle("Diagonal profile of the phase-averaged seed-specific map (black lines: seed detuning and half of it)", fontsize=10, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(V8, "fringe_sweep.png"), dpi=120); plt.close(fig)
