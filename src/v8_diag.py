"""v8 steps 2, 4, 5 (CPU): what is wrong with the physics model's seed-specific map pattern?

Inputs: 60 groups of same-wavelength pool cases (measured maps), the BASE's predictions for the same
cases and for an 8 x 8 phase grid at each group's anchor (results_v8/members_*.npz, grid_*.npz), at
the calibrated noise and 10 dB below; LL^T (v5 reference, seed 0) as a noise-free reference.

  A  variance budget: wavelength-only part, phase harmonics cos(m phi1 + n phi2), remainder
  B  per-component match between model and data (as is / with a free phase rotation per group)
  C  step 2: do the phase rotations follow a function of seed frequency (delay, chirp)?
  D  per-group phase alignment with cross-validation (largest gain any per-seed phase fix can give)
  E  step 4: location test (diagonal pixel shift, stretch about the pump)
Writes results_v8/diag.json and figures.
"""
import os, sys, json, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v8_common as C8
import v5_ref as R
from v8_common import V8, OFF, HARM, DEV

INK, MUTED, BLUE, GREY, RED, ORANGE = "#1f2430", "#6b7280", "#3b6fb6", "#9aa3af", "#b4472f", "#c9772b"
HN = [f"({m},{n})" for m, n in HARM]


def llt_fn(D):
    ck = torch.load(os.path.join(C.CK5, "ref_llt_s0.pt"), map_location=DEV, weights_only=False)
    net = R.build(False, D.torch("train")); net.load_state_dict(ck["state"]); net.eval()
    mu, sd = ck["mu"].to(DEV), ck["sd"].to(DEV)

    def f(seeds, idx):
        out = []
        with torch.no_grad():
            for i in range(0, len(seeds), 512):
                s = torch.as_tensor(np.asarray(seeds[i:i + 512]), dtype=torch.float32, device=DEV)
                ix = torch.as_tensor(np.asarray(idx[i:i + 512]), dtype=torch.float32, device=DEV)
                out.append(net(R.make_x(s, ix, mu, sd))[1].cpu().numpy())
        return np.concatenate(out)
    return f


def off(x):
    return x[..., OFF]


def shift_diag(M, d):
    """M[i + d, j + d] with NaN outside."""
    out = np.full_like(M, np.nan)
    n = M.shape[0]
    if d >= 0:
        out[:n - d, :n - d] = M[d:, d:]
    else:
        out[-d:, -d:] = M[:n + d, :n + d]
    return out


def stretch(M, wl, s):
    """Model map resampled so that features move away from the pump by the factor s (both axes)."""
    x = wl[::-1]                                             # ascending
    src = C8.LAM_P + (x - C8.LAM_P) / s
    A = M[::-1][:, ::-1]
    t1 = np.stack([np.interp(src, x, A[:, j], left=np.nan, right=np.nan) for j in range(A.shape[1])], 1)
    t2 = np.stack([np.interp(src, x, t1[i], left=np.nan, right=np.nan) for i in range(A.shape[0])], 0)
    return t2[::-1][:, ::-1]


def nancorr(a, b, mask):
    ok = mask & np.isfinite(a) & np.isfinite(b)
    return (a[ok] * b[ok]).sum(), (a[ok] ** 2).sum(), (b[ok] ** 2).sum()


def main():
    D = C.V5Data()
    mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64)
    wl = np.asarray(D.ds.corr_wl, dtype=np.float64) + 0.8
    groups = C8.build_groups(D)
    G = len(groups)
    mem = {k: np.load(os.path.join(V8, f"members_n{k}.npz")) for k in ("+0", "-10")}
    grid = {k: np.load(os.path.join(V8, f"grid_n{k}.npz")) for k in ("+0", "-10")}
    assert np.array_equal(mem["+0"]["idx"], np.concatenate([g["idx"] for g in groups]))
    llt = llt_fn(D)
    gid = mem["+0"]["gid"]
    NG = grid["+0"]["map"].shape[1]
    ph_g = 2 * np.pi * np.arange(NG) / NG
    P1, P2 = np.meshgrid(ph_g, ph_g, indexing="ij")
    rng = np.random.default_rng(3)
    SRC = ["data", "model", "model-10", "llt"]
    LAB = dict(data="measured", model="physics (BASE)", **{"model-10": "physics, noise -10 dB"}, llt="LLᵀ")
    acc = {s: dict(tot=0.0, a0=0.0, h=np.zeros(len(HARM))) for s in SRC}
    npx_cases = 0
    comp = {s: dict(a0=[0.0, 0.0, 0.0], h_re=np.zeros(len(HARM)), h_abs=np.zeros(len(HARM)), h_flip=np.zeros(len(HARM)), pm=np.zeros(len(HARM))) for s in SRC[1:]}
    rel = dict(a0=[0.0, 0.0, 0.0], h=np.zeros(len(HARM)), pA=np.zeros(len(HARM)), pB=np.zeros(len(HARM)))
    pd_h = np.zeros(len(HARM))
    theta = {s: np.zeros((G, len(HARM))) for s in SRC[1:]}; wgt = {s: np.zeros((G, len(HARM))) for s in SRC[1:]}
    overall = {s: [0.0, 0.0, 0.0] for s in SRC[1:]}
    align = {s: dict(n0=0.0, ncv=0.0, nbest=0.0, nflip=0.0, pd=0.0, pm=0.0, delta=[]) for s in ("model", "model-10", "llt")}
    DS = np.arange(-6, 7); SS = np.round(np.linspace(0.85, 1.15, 13), 3)
    loc = {s: {p: dict(shift=np.zeros((len(DS), 3)), stretch=np.zeros((len(SS), 3))) for p in ("a0", "phase")} for s in SRC[1:]}
    om = np.array([C8.omega(g["anchor"]) for g in groups])            # (G, 2) rad/ps
    for gi, g in enumerate(groups):
        Dm = C8.group_maps(D, g).astype(np.float64)
        ph = g["seeds"][:, 2:4].astype(np.float64)
        n = len(Dm)
        sel = gid == gi
        maps = dict(data=Dm, model=mem["+0"]["map"][sel].astype(np.float64), **{"model-10": mem["-10"]["map"][sel].astype(np.float64)}, llt=llt(g["seeds"], g["idx"]).astype(np.float64))
        fit = {s: C8.harmonic_fit(ph, maps[s]) for s in SRC}
        perm = rng.permutation(n); hA, hB = perm[:n // 2], perm[n // 2:]
        fA = C8.harmonic_fit(ph[hA], Dm[hA]); fB = C8.harmonic_fit(ph[hB], Dm[hB])
        npx_cases += n
        # ---- A: variance budget (off-diagonal, mean over pixels, summed over cases)
        acc["data"]["tot"] += (off(Dm - mu) ** 2).mean(-1).sum()
        acc["data"]["a0"] += n * (off(fA[0] - mu) * off(fB[0] - mu)).mean()
        acc["data"]["h"] += n * 0.5 * np.real(off(fA[1]) * np.conj(off(fB[1]))).mean(-1)
        for s in SRC[1:]:
            acc[s]["tot"] += (off(maps[s] - mu) ** 2).mean(-1).sum()
            acc[s]["a0"] += n * (off(fit[s][0] - mu) ** 2).mean()
            acc[s]["h"] += n * 0.5 * (np.abs(off(fit[s][1])) ** 2).mean(-1)
        # ---- B: per-component match
        Zd = off(fit["data"][1]); ad = off(fit["data"][0] - mu)
        rel["a0"] = [rel["a0"][0] + (off(fA[0] - mu) * off(fB[0] - mu)).sum(), rel["a0"][1] + (off(fA[0] - mu) ** 2).sum(), rel["a0"][2] + (off(fB[0] - mu) ** 2).sum()]
        rel["h"] += np.real(off(fA[1]) * np.conj(off(fB[1]))).sum(-1); rel["pA"] += (np.abs(off(fA[1])) ** 2).sum(-1); rel["pB"] += (np.abs(off(fB[1])) ** 2).sum(-1)
        pd_h += (np.abs(Zd) ** 2).sum(-1)
        for s in SRC[1:]:
            Zm = off(fit[s][1]); am = off(fit[s][0] - mu)
            c = comp[s]
            c["a0"] = [c["a0"][0] + (ad * am).sum(), c["a0"][1] + (ad ** 2).sum(), c["a0"][2] + (am ** 2).sum()]
            gam = (Zd * np.conj(Zm)).sum(-1)
            c["h_re"] += gam.real; c["h_abs"] += np.abs(gam); c["h_flip"] += np.abs((Zd * Zm).sum(-1)); c["pm"] += (np.abs(Zm) ** 2).sum(-1)
            theta[s][gi] = np.angle(gam); wgt[s][gi] = np.abs(gam)
            A_, B_ = off(Dm - mu), off(maps[s] - mu)
            overall[s] = [overall[s][0] + (A_ * B_).sum(), overall[s][1] + (A_ ** 2).sum(), overall[s][2] + (B_ ** 2).sum()]
        # ---- D: per-group phase alignment with the anchor grid (cross-validated)
        gl = llt(np.stack([np.full(NG * NG, g["anchor"][0]), np.full(NG * NG, g["anchor"][1]), P1.ravel(), P2.ravel()], 1), np.full(NG * NG, float(np.median(g["idx"])))).reshape(NG, NG, 82, 82)
        grids = dict(model=grid["+0"]["map"][gi].astype(np.float64), **{"model-10": grid["-10"]["map"][gi].astype(np.float64)}, llt=gl.astype(np.float64))
        kk = np.fft.fftfreq(NG) * NG
        K1, K2 = np.meshgrid(kk, kk, indexing="ij")
        dgrid = 2 * np.pi * np.arange(32) / 32
        A_ = off(Dm - mu)                                                          # (n, npix)
        for s in align:
            Bk = np.fft.fft2(off(grids[s]), axes=(0, 1)) / (NG * NG)               # (8, 8, npix)
            Bk[0, 0] -= off(mu)
            proj = np.einsum("cp,klp->ckl", A_, Bk)                                # (n, 8, 8) complex
            E = np.exp(1j * (K1[None] * ph[:, 0, None, None] + K2[None] * ph[:, 1, None, None]))
            Ef = np.conj(E)                                                        # phase sign flipped
            rot = np.exp(1j * (K1[None, None] * dgrid[:, None, None, None] + K2[None, None] * dgrid[None, :, None, None]))   # (32, 32, 8, 8)

            def N(idx_, EE=E):
                S = (proj[idx_] * EE[idx_]).sum(0)
                return np.real((S[None, None] * rot).sum((-1, -2)))                # (32, 32)
            NA, NB, Nall = N(hA), N(hB), N(np.arange(n))
            iA, iB = np.unravel_index(NA.argmax(), NA.shape), np.unravel_index(NB.argmax(), NB.shape)
            a = align[s]
            a["n0"] += Nall[0, 0]; a["ncv"] += NB[iA] + NA[iB]; a["nbest"] += Nall.max()
            a["nflip"] += N(np.arange(n), Ef).max()
            a["pd"] += (A_ ** 2).sum(); a["pm"] += n * (np.abs(Bk) ** 2).sum()
            ib = np.unravel_index(Nall.argmax(), Nall.shape)
            a["delta"].append([float(dgrid[ib[0]]), float(dgrid[ib[1]]), float(Nall.max()), float(Nall[0, 0])])
        # ---- E: location test on the wavelength part and on the phase-dependence power
        Xd = dict(a0=fit["data"][0] - mu, phase=np.sqrt((np.abs(fit["data"][1]) ** 2).sum(0)))
        for s in SRC[1:]:
            Xm = dict(a0=fit[s][0] - mu, phase=np.sqrt((np.abs(fit[s][1]) ** 2).sum(0)))
            for p in ("a0", "phase"):
                xd = Xd[p] - (Xd[p][OFF].mean() if p == "phase" else 0.0); xm = Xm[p] - (Xm[p][OFF].mean() if p == "phase" else 0.0)
                for i, d in enumerate(DS):
                    loc[s][p]["shift"][i] += nancorr(xd, shift_diag(xm, int(d)), OFF)
                for i, sc in enumerate(SS):
                    loc[s][p]["stretch"][i] += nancorr(xd, stretch(xm, wl, float(sc)), OFF)
        print(f"group {gi + 1}/{G} ({n} cases)", flush=True)

    out = dict(n_groups=G, n_cases=int(npx_cases), harmonics=HN)
    out["budget"] = {s: dict(total=acc[s]["tot"] / npx_cases, wavelength_part=acc[s]["a0"] / npx_cases, harmonics=(acc[s]["h"] / npx_cases).tolist()) for s in SRC}
    for s in SRC:
        b = out["budget"][s]; b["phase_part"] = float(np.sum(b["harmonics"])); b["remainder"] = b["total"] - b["wavelength_part"] - b["phase_part"]
    out["overall_corr"] = {s: v[0] / math.sqrt(v[1] * v[2]) for s, v in overall.items()}
    out["overall_size"] = {s: math.sqrt(v[2] / v[1]) for s, v in overall.items()}
    out["data_reliability"] = dict(wavelength_part=rel["a0"][0] / math.sqrt(rel["a0"][1] * rel["a0"][2]), harmonics=(rel["h"] / np.sqrt(rel["pA"] * rel["pB"])).tolist())
    out["match"] = {}
    for s in SRC[1:]:
        c = comp[s]; den = np.sqrt(pd_h * c["pm"])
        out["match"][s] = dict(wavelength_part=c["a0"][0] / math.sqrt(c["a0"][1] * c["a0"][2]), harm_as_is=(c["h_re"] / den).tolist(), harm_rotated=(c["h_abs"] / den).tolist(),
                               harm_sign_flipped_rotated=(c["h_flip"] / den).tolist())
    # ---- C: delay / chirp regression of the rotation angles
    tau = np.round(np.arange(-10, 10.0001, 0.02), 2); d0 = 2 * np.pi * np.arange(24) / 24
    mm = np.array([h[0] for h in HARM], dtype=np.float64); nn_ = np.array([h[1] for h in HARM], dtype=np.float64)
    out["delay_fit"] = {}
    curves = {}
    for s in ("model-10", "model", "llt"):
        use = [0, 1, 2, 3]                                               # (1,0), (0,1), (1,-1), (1,1)
        th, w = theta[s][:, use], wgt[s][:, use]
        lin = (mm[use][None] * om[:, 0:1] + nn_[use][None] * om[:, 1:2])          # (G, H): sum m Omega
        cst = (mm[use] + nn_[use])[None]

        def J(om_lin, th_=th):
            ph_ = th_[None, None] - tau[:, None, None, None] * om_lin[None, None] - d0[None, :, None, None] * cst[None, None]
            return (w[None, None] * np.cos(ph_)).sum((-1, -2)) / w.sum()          # (tau, d0)
        Jm = J(lin)
        i, j = np.unravel_index(Jm.argmax(), Jm.shape)
        null = []
        for _ in range(200):
            p_ = rng.permutation(G)
            null.append(J(lin[p_]).max())
        curves[s] = Jm.max(1)
        out["delay_fit"][s] = dict(best_tau_ps=float(tau[i]), best_offset_rad=float(d0[j]), score=float(Jm[i, j]), score_at_zero=float(J(lin)[np.argmin(np.abs(tau)), 0]),
                                   null_95=float(np.percentile(null, 95)), null_max=float(np.max(null)),
                                   resultant_no_fit={HN[h]: float(abs((wgt[s][:, h] * np.exp(1j * theta[s][:, h])).sum()) / wgt[s][:, h].sum()) for h in range(len(HARM))},
                                   mean_angle={HN[h]: float(np.angle((wgt[s][:, h] * np.exp(1j * theta[s][:, h])).sum())) for h in range(len(HARM))})
    out["alignment"] = {}
    for s, a in align.items():
        den = math.sqrt(a["pd"] * a["pm"])
        dl = np.array(a["delta"])
        out["alignment"][s] = dict(corr_as_is=a["n0"] / den, corr_cross_validated_offsets=0.5 * a["ncv"] / den * 2 / 1.0 if False else a["ncv"] / den, corr_best_in_sample=a["nbest"] / den,
                                   corr_sign_flipped_best=a["nflip"] / den, offsets=dl.tolist())
    out["location"] = {s: {p: dict(shift_px=DS.tolist(), shift_corr=(v["shift"][:, 0] / np.sqrt(v["shift"][:, 1] * v["shift"][:, 2])).tolist(),
                                   stretch=SS.tolist(), stretch_corr=(v["stretch"][:, 0] / np.sqrt(v["stretch"][:, 1] * v["stretch"][:, 2])).tolist()) for p, v in d.items()} for s, d in loc.items()}
    out["anchors"] = [g["anchor"].tolist() for g in groups]; out["omega"] = om.tolist()
    out["theta"] = {s: theta[s].tolist() for s in theta}; out["theta_weight"] = {s: wgt[s].tolist() for s in wgt}
    C.jdump(out, os.path.join(V8, "diag.json"))

    # ------------------------------------------------------------------ figures
    def clean(ax):
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(labelsize=8, colors=MUTED); ax.grid(color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
    # budget
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    parts = [("wavelength-only part", "wavelength_part", "#1d3f73"), ("phase-dependent part (12 harmonics)", "phase_part", "#6f9bd1"), ("remainder (noise, drift, higher terms)", "remainder", "#d1d5db")]
    y = np.arange(len(SRC))[::-1]
    left = np.zeros(len(SRC))
    for lab_, key, col in parts:
        v = np.array([max(out["budget"][s][key], 0) for s in SRC]) * 1e3
        ax.barh(y, v, left=left, color=col, height=0.6, label=lab_, edgecolor="white", linewidth=1.5)
        for yi, vi, li in zip(y, v, left):
            if vi > 0.25:
                ax.text(li + vi / 2, yi, f"{vi:.2f}", ha="center", va="center", fontsize=8, color="white" if key != "remainder" else INK)
        left += v
    ax.set_yticks(y); ax.set_yticklabels([LAB[s] for s in SRC], fontsize=9); ax.set_xlabel("mean squared seed-specific signal per off-diagonal pixel (x 1e-3)", fontsize=8)
    ax.legend(fontsize=8, frameon=False, loc="lower right"); clean(ax); ax.grid(axis="y", visible=False)
    ax.set_title("Where the seed-specific map variance sits (60 same-wavelength groups, 5,524 measured cases)", fontsize=10, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(V8, "variance_budget.png"), dpi=150); plt.close(fig)
    # harmonic match
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1, 1]))
    x = np.arange(len(HARM)); wbar = 0.27
    for ax, s in zip(axs, ("model-10", "llt")):
        m_ = out["match"][s]
        ax.bar(x - wbar, out["data_reliability"]["harmonics"], wbar, color=GREY, label="measured vs measured (split halves)")
        ax.bar(x, m_["harm_rotated"], wbar, color="#6f9bd1", label="model vs measured, free phase rotation per group")
        ax.bar(x + wbar, m_["harm_as_is"], wbar, color="#1d3f73", label="model vs measured, as is")
        ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(x); ax.set_xticklabels(HN, fontsize=8); ax.set_ylim(-0.3, 1.0)
        ax.set_title(f"{LAB[s]}: match of each phase harmonic (m, n) = cos(m phi1 + n phi2)", fontsize=9, loc="left", color=INK); clean(ax)
    axs[0].legend(fontsize=7.5, frameon=False, loc="upper right"); axs[0].set_ylabel("pattern correlation of the harmonic's map", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(V8, "harmonic_match.png"), dpi=150); plt.close(fig)
    # phase offsets
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (h, col_om, ttl) in zip(axs[:2], ((0, 0, "harmonic (1,0): rotation vs frequency offset of seed 1"), (1, 1, "harmonic (0,1): rotation vs frequency offset of seed 2"))):
        w_ = wgt["model-10"][:, h]
        ax.scatter(om[:, col_om], theta["model-10"][:, h], s=10 + 60 * w_ / w_.max(), color=BLUE, alpha=0.8, label="physics, noise -10 dB")
        w2 = wgt["llt"][:, h]
        ax.scatter(om[:, col_om], theta["llt"][:, h], s=10 + 60 * w2 / w2.max(), color=GREY, alpha=0.7, label="LLᵀ (should sit at 0)")
        ax.axhline(0, color=INK, lw=0.8); ax.set_ylim(-np.pi, np.pi); ax.set_xlabel("seed frequency offset from the pump (rad/ps)", fontsize=8); ax.set_ylabel("phase rotation model -> measured (rad)", fontsize=8)
        ax.set_title(ttl, fontsize=9, loc="left", color=INK); clean(ax)
    axs[0].legend(fontsize=7.5, frameon=False)
    for s, col in (("model-10", BLUE), ("llt", GREY)):
        axs[2].plot(tau, curves[s], color=col, lw=1.5, label=f"{LAB[s]} (95% of shuffled: {out['delay_fit'][s]['null_95']:.2f})")
    axs[2].set_xlabel("assumed seed delay (ps)", fontsize=8); axs[2].set_ylabel("consistency of the rotations (0-1)", fontsize=8)
    axs[2].set_title("Does one delay explain the rotations?", fontsize=9, loc="left", color=INK); axs[2].legend(fontsize=7.5, frameon=False); clean(axs[2])
    fig.tight_layout(); fig.savefig(os.path.join(V8, "phase_offsets.png"), dpi=150); plt.close(fig)
    # location
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
    for r_, p in enumerate(("a0", "phase")):
        for c_, (key, xs, xl) in enumerate((("shift", DS, "diagonal shift of the model map (pixels)"), ("stretch", SS, "stretch of the model map about the pump wavelength"))):
            ax = axs[r_, c_]
            for s, col in (("model", "#6f9bd1"), ("model-10", "#1d3f73"), ("llt", GREY)):
                ax.plot(xs, out["location"][s][p][key + "_corr"], "-o", ms=3.5, lw=1.8, color=col, label=LAB[s])
            ax.axvline(0 if key == "shift" else 1, color=INK, lw=0.8, ls=":")
            ax.set_xlabel(xl, fontsize=8); ax.set_ylabel("correlation with the measured map", fontsize=8)
            ax.set_title(("wavelength-only part" if p == "a0" else "strength of the phase dependence") + (": shift" if key == "shift" else ": stretch"), fontsize=9, loc="left", color=INK); clean(ax)
    axs[0, 0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(V8, "location_scan.png"), dpi=150); plt.close(fig)
    # ---- console summary
    print(json.dumps({k: out[k] for k in ("overall_corr", "overall_size", "data_reliability")}, indent=1)[:1500])
    for s in SRC:
        b = out["budget"][s]
        print(f"budget {s:9s} total {b['total'] * 1e3:.3f} wl {b['wavelength_part'] * 1e3:.3f} phase {b['phase_part'] * 1e3:.3f} rem {b['remainder'] * 1e3:.3f} | harm " + " ".join(f"{v * 1e3:.2f}" for v in b["harmonics"]))
    for s in SRC[1:]:
        m_ = out["match"][s]
        print(f"match {s:9s} wl {m_['wavelength_part']:+.3f} | as is " + " ".join(f"{v:+.2f}" for v in m_["harm_as_is"]) + " | rotated " + " ".join(f"{v:.2f}" for v in m_["harm_rotated"]) + " | flipped " + " ".join(f"{v:.2f}" for v in m_["harm_sign_flipped_rotated"]))
    for s, a in out["alignment"].items():
        print(f"alignment {s:9s} as is {a['corr_as_is']:+.3f} cross-validated offsets {a['corr_cross_validated_offsets']:+.3f} in-sample best {a['corr_best_in_sample']:+.3f} sign-flipped best {a['corr_sign_flipped_best']:+.3f}")
    for s, d in out["delay_fit"].items():
        print(f"delay {s:9s} tau {d['best_tau_ps']:+.2f} ps score {d['score']:.3f} (zero {d['score_at_zero']:.3f}; shuffled 95% {d['null_95']:.3f}, max {d['null_max']:.3f}) | resultant " + " ".join(f"{k}:{v:.2f}" for k, v in list(d['resultant_no_fit'].items())[:4]))
    for s in SRC[1:]:
        for p in ("a0", "phase"):
            L = out["location"][s][p]
            print(f"location {s:9s} {p:5s} shift best {DS[int(np.argmax(L['shift_corr']))]:+d} px ({max(L['shift_corr']):.3f} vs {L['shift_corr'][6]:.3f} at 0) | stretch best {SS[int(np.argmax(L['stretch_corr']))]:.3f} ({max(L['stretch_corr']):.3f} vs {L['stretch_corr'][6]:.3f} at 1)")


if __name__ == "__main__":
    main()
