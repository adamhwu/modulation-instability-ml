"""v2 detector-axis check (spectra only, val/test cases excluded).

Correlates the seed-dependent part of the measured mean spectra with FWM idler templates
(omega_i = 2 omega_p - omega_s, pump fixed at 1556.8 nm) as a function of the axis offset
delta, defined by  true wavelength = labelled wavelength + delta.  Writes
results_v2/axis_check.json and results_v2/axis_fix.png.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = np.load(os.path.join(ROOT, "results", "data_cache.npz"))
spec, wl, seeds = d["spec"], d["spec_wl"], d["seeds"]
keep = np.setdiff1d(np.arange(len(spec)), np.concatenate([d["val"], d["test"]]))
S, sd = spec[keep], seeds[keep]
n = S / S.sum(1, keepdims=True)
R = n - n.mean(0); R = R / R.std(0, keepdims=True)
mask = wl > 1557.6


def corr(delta, lp=1556.8, sig=0.3, idx=None):
    lam_true = wl + delta
    T = np.zeros_like(R)
    for s in (0, 1):
        li = 1 / (2 / lp - 1 / sd[:, s:s + 1])
        T += np.exp(-0.5 * ((lam_true[None, :] - li) / sig) ** 2)
    T = (T - T.mean(0)) / (T.std(0, keepdims=True) + 1e-12)
    rr, tt = (R, T) if idx is None else (R[idx], T[idx])
    return float((rr[:, mask] * tt[:, mask]).mean())


deltas = np.round(np.arange(-1.5, 1.51, 0.05), 2)
c = np.array([corr(x) for x in deltas])
best = float(deltas[np.argmax(c)])
# bootstrap over cases for the location of the maximum
rng = np.random.default_rng(0)
boots = []
fine = np.round(np.arange(0.3, 1.31, 0.05), 2)
for b in range(30):
    idx = rng.integers(0, len(R), len(R))
    boots.append(fine[np.argmax([corr(x, idx=idx) for x in fine])])
ci = (float(np.percentile(boots, 5)), float(np.percentile(boots, 95)))
m = n.mean(0) / n.mean(0).max()
# short-wavelength edge: labelled wavelength where the mean spectrum crosses half of the first lobe
lobe = m[wl < 1556.7].max()
order = np.argsort(wl)
w_s, m_s = wl[order], m[order]
j = np.where(m_s >= 0.5 * lobe)[0][0]
edge_lab = float(np.interp(0.5 * lobe, [m_s[j - 1], m_s[j]], [w_s[j - 1], w_s[j]]))
res = dict(best_delta=best, delta_ci90=ci, corr_at_best=float(c.max()), corr_at_0=float(corr(0.0)),
           edge_labelled_nm=edge_lab, edge_implied_delta_if_ROI_starts_1557=1557.0 - edge_lab,
           n_cases=int(len(R)), chosen_delta=0.8)
json.dump(res, open(os.path.join(ROOT, "results_v2", "axis_check.json"), "w"), indent=1)
print(res)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(wl, m, ".-", c="#1f5fa8", ms=3)
ax[0].axvline(1556.8, c="0.5", ls="--", lw=1)
ax[0].text(1556.85, 0.05, "pump if labels\nwere true (1556.8)", fontsize=8, color="0.35")
ax[0].axvline(1556.8 - 0.8, c="#b03a2e", lw=1.5)
ax[0].text(1556.05, 0.93, "pump after fix\n(labelled 1556.0)", fontsize=8, color="#b03a2e", ha="left")
ax[0].axvline(edge_lab, c="#b03a2e", ls=":", lw=1)
ax[0].set_xlabel("labelled wavelength (nm)"); ax[0].set_ylabel("mean spectrum (rel.)")
ax[0].set_title("Mean measured spectrum (59,700 cases)")
ax[1].plot(deltas, c, c="#1f5fa8")
ax[1].axvline(best, c="#b03a2e", lw=1.5); ax[1].axvline(0, c="0.5", ls="--", lw=1)
ax[1].axvspan(*ci, color="#b03a2e", alpha=0.15)
ax[1].set_xlabel("axis offset δ (nm), true = labelled + δ"); ax[1].set_ylabel("correlation with idler template")
ax[1].set_title(f"Seed→idler alignment peaks at δ = {best:+.2f} nm")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "results_v2", "axis_fix.png"), dpi=110)
