"""v3 unit tests (val cases only).

    python src/v3_tests.py fd            finite-difference check of the hand-written tangents
    python src/v3_tests.py lna           LNA vs 4096-shot Monte Carlo along the fibre -> z*
    python src/v3_tests.py sigma KSTAR   sigma-point maps vs 4096-shot MC on 10 val cases
Results are merged into results_v3/unit_tests.json.
"""
import os, sys, json, math, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig, shot_stats
from data import Dataset
from train import draw_xi, DEV
import statprop as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results_v2"); V3 = os.path.join(ROOT, "results_v3")
OUT = os.path.join(V3, "unit_tests.json")
GP0_REF = json.load(open(os.path.join(V2, "A_fix", "learned_params.json")))["gP0"]


def load(variant="ABC", dtype=torch.float32, zero_corr=False):
    ds = Dataset()
    cfgd = json.load(open(os.path.join(V2, "ABC_s0", "config.json")))
    m = MIModel(PhysConfig(**cfgd["cfg"]), ds.wl, variant, DEV, rdtype=dtype)
    if dtype == torch.float64:
        m.double()
    sd = torch.load(os.path.join(V2, "checkpoints", "ABC_s0_best.pt"), map_location=DEV, weights_only=False)["model"]
    m.load_state_dict(sd, strict=False)
    if zero_corr:
        with torch.no_grad():
            m.disp_corr.zero_(); m.gamma_corr.zero_()
    return m, ds


def save(key, val):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = val
    json.dump(d, open(OUT, "w"), indent=1)


def rm(a, b):
    return float(torch.sqrt(((a - b) ** 2).mean()))


@torch.no_grad()
def mc_taps(m, seeds, idx, xi, taps, det_noise=False):
    """Monte Carlo spectra/maps at intermediate depths."""
    N = m.cfg.N; P = m.det_lam.shape[0]
    pd = m.pump_drift(idx)
    Af = m.input_field(seeds, xi[:, :N], xi[:, N].imag * math.sqrt(2.0))
    H = torch.exp(m.lin_logH()); g = m.gamma_eff()[None, :] * pd[:, None]
    sc = (m.gain(idx) * math.exp(-m.alpha * m.cfg.L))[:, None, None]
    out = {}; k = 0
    for t in taps:
        Af, _ = m._segment(Af, k, t, H, g, 0); k = t
        S = m.detect(Af) * sc
        if det_noise:
            S = S + torch.exp(m.log_det_noise) * (xi[:, N:N + P].real * math.sqrt(2.0))[None]
        mean, rmap = shot_stats(S)
        out[t] = (mean + m.bg, rmap)
    return out


@torch.no_grad()
def lna_taps(m, basis, seeds, idx, taps, det_noise=False):
    pd = m.pump_drift(idx)
    A = sp.input_mean(m, seeds)
    W = sp.input_columns(m, basis)[None].expand(seeds.shape[0], -1, -1)
    out = {}; k = 0
    for t in taps:
        A, W, _, _ = sp.lna_run(m, A, W, pd, k0=k, k1=t, ckpt=False); k = t
        out[t] = sp.gauss_stats(m, basis, A, W, idx, det_noise)
    return out


def test_fd():
    m, ds = load(dtype=torch.float64)
    va = ds.torch_split("val", DEV)
    seeds, idx = va["seeds"][:2].double(), va["idx"][:2]
    basis = sp.Basis(m, GP0_REF)
    res = {}
    with torch.no_grad():
        pd = m.pump_drift(idx)
        A0 = sp.input_mean(m, seeds)
        W0 = sp.input_columns(m, basis)[None].expand(2, -1, -1)
        for k1 in (30, 70, 154):
            A1, W1, _, _ = sp.lna_run(m, A0, W0, pd, k1=k1, ckpt=False)
            errs = []
            gen = torch.Generator(device=DEV).manual_seed(0)
            for trial in range(4):
                c = torch.randn(W0.shape[1], generator=gen, device=DEV, dtype=torch.float64)
                d = torch.einsum("r,brn->bn", c.to(W0.dtype), W0)
                eps = 1e-6
                Ap, _, _ = sp.paths_run(m, (A0 + eps * d)[:, None], pd, 0, k1, ckpt=False)
                Am, _, _ = sp.paths_run(m, (A0 - eps * d)[:, None], pd, 0, k1, ckpt=False)
                fd = (Ap - Am)[:, 0] / (2 * eps)
                an = torch.einsum("r,brn->bn", c.to(W1.dtype), W1)
                errs.append(float((fd - an).abs().pow(2).sum().sqrt() / fd.abs().pow(2).sum().sqrt()))
            # mean path must equal the plain network
            Ac, _, _ = sp.paths_run(m, A0[:, None], pd, 0, k1, ckpt=False)
            res[str(k1)] = dict(tangent_rel_err_max=max(errs), mean_rel_err=float((Ac[:, 0] - A1).abs().max() / A1.abs().max()))
            print(f"FD check layers 0..{k1}: tangent rel err max {max(errs):.2e}, mean path rel err {res[str(k1)]['mean_rel_err']:.2e}")
    save("fd_check", res)


def test_lna(n_cases=6, shots=4096, nocorr=False):
    m, ds = load("A", zero_corr=True) if nocorr else load()
    va = ds.torch_split("val", DEV)
    seeds, idx = va["seeds"][:n_cases], va["idx"][:n_cases]
    taps = [4, 8, 11, 16, 22, 28, 33, 39, 44, 51, 60, 70, 80, 95, 110, 130, 154]
    mcs = []
    for b in range(2):
        xi = draw_xi(shots, m.cfg.N, torch.Generator().manual_seed(100 + b))
        parts = [mc_taps(m, seeds[i:i + 2], idx[i:i + 2], xi, taps) for i in range(0, n_cases, 2)]
        mcs.append({t: (torch.cat([p[t][0] for p in parts]), torch.cat([p[t][1] for p in parts])) for t in taps})
    rows = []
    lnas = {}
    for nb in (128, m.nb):
        basis = sp.Basis(m, GP0_REF, n_bins=nb)
        lnas[nb] = lna_taps(m, basis, seeds, idx, taps)
        det_in = float(torch.isin(basis.dbins, basis.bins).float().mean())
        print(f"basis {nb} bins: input-noise power kept {basis.noise_frac:.3f} of all bins, {basis.band_noise_frac:.3f} of the band; "
              f"{det_in:.2f} of detector-window bins included")
        save(f"basis_{nb}", dict(noise_frac_all=basis.noise_frac, noise_frac_band=basis.band_noise_frac, det_bins_included=det_in))
    for t in taps:
        mc_map = 0.5 * (mcs[0][t][1] + mcs[1][t][1]); mc_spec = 0.5 * (mcs[0][t][0] + mcs[1][t][0])
        row = dict(layer=t, z_m=t * m.dz * 1000, mc_mc_map=rm(mcs[0][t][1], mcs[1][t][1]),
                   mc_mc_spec_rel=rm(mcs[0][t][0], mcs[1][t][0]) / float(mc_spec.abs().mean()))
        for nb in lnas:
            tag = "128" if nb == 128 else "all"
            row[f"lna{tag}_map"] = rm(lnas[nb][t][1], mc_map)
            row[f"lna{tag}_spec_rel"] = rm(lnas[nb][t][0], mc_spec) / float(mc_spec.abs().mean())
            row[f"lna{tag}_spec_ratio"] = float((lnas[nb][t][0] - m.bg).mean() / (mc_spec - m.bg).mean())
        rows.append(row)
        print(" ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
    # z*: deepest tap up to which the 128-bin LNA map stays within max(2 x MC-MC floor, 0.02) of MC
    ok = [r["lna128_map"] <= max(2 * r["mc_mc_map"], 0.02) for r in rows]
    zs = 0
    for r, o in zip(rows, ok):
        if not o:
            break
        zs = r["layer"]
    okA = [r["lnaall_map"] <= max(2 * r["mc_mc_map"], 0.02) for r in rows]
    zsA = 0
    for r, o in zip(rows, okA):
        if not o:
            break
        zsA = r["layer"]
    if nocorr:
        save("lna_vs_mc_corrections_off", dict(rows=rows, z_star_layer=zs, z_star_layer_allbins=zsA))
        print(f"[corrections off] z* 128 bins: layer {zs}; all bins: layer {zsA}")
        return
    save("lna_vs_mc", dict(rows=rows, z_star_layer=zs, z_star_m=zs * m.dz * 1000, z_star_layer_allbins=zsA,
                           shots=shots, n_cases=n_cases, det_noise=False))
    print(f"z* (128 bins) = layer {zs} ({zs*m.dz*1000:.0f} m); with all band bins: layer {zsA}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = [r["z_m"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(z, [r["lna128_map"] for r in rows], "o-", c="#0072b2", label="LNA (top 128 bins) vs MC")
    ax[0].semilogy(z, [r["lnaall_map"] for r in rows], "s--", c="#56b4e9", label=f"LNA (all {m.nb} band bins) vs MC")
    ax[0].semilogy(z, [r["mc_mc_map"] for r in rows], "o-", c="0.5", label="MC vs MC (shot-noise floor)")
    if zs:
        ax[0].axvline(zs * m.dz * 1000, c="#b03a2e", lw=1); ax[0].text(zs * m.dz * 1000 + 4, ax[0].get_ylim()[0] * 1.5, "z*", color="#b03a2e")
    ax[0].set_xlabel("propagation distance (m)"); ax[0].set_ylabel("map RMSE"); ax[0].set_title("Correlation map: LNA vs 4096-shot Monte Carlo")
    ax[1].semilogy(z, [r["lna128_spec_ratio"] for r in rows], "o-", c="#0072b2", label="top 128 bins")
    ax[1].semilogy(z, [r["lnaall_spec_ratio"] for r in rows], "s--", c="#56b4e9", label="all band bins")
    ax[1].axhline(1, c="0.5", lw=1)
    ax[1].set_xlabel("propagation distance (m)"); ax[1].set_ylabel("LNA / MC detected power"); ax[1].set_title("Mean detected power: LNA relative to MC")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(V3, "lna_vs_mc.png"), dpi=110)


def test_sigma(k_star, n_cases=10, shots=4096):
    res = {}
    for tag, variant, zero in (("corrections_off", "A", True), ("abc_as_trained", "ABC", False)):
        m, ds = load(variant, zero_corr=zero)
        va = ds.torch_split("val", DEV)
        seeds, idx = va["seeds"][:n_cases], va["idx"][:n_cases]
        maps, specs = [], []
        for b in range(2):
            xi = draw_xi(shots, m.cfg.N, torch.Generator().manual_seed(200 + b))
            with torch.no_grad():
                o = [m(seeds[i:i + 2], idx[i:i + 2], xi, use_ckpt=False) for i in range(0, n_cases, 2)]
            maps.append(torch.cat([q["map"] for q in o])); specs.append(torch.cat([q["spec"] for q in o]))
        mc_map, mc_spec = 0.5 * (maps[0] + maps[1]), 0.5 * (specs[0] + specs[1])
        r = dict(mc_mc_map=rm(maps[0], maps[1]), mc_mc_spec=rm(specs[0], specs[1]),
                 mc_vs_data_map=rm(mc_map, va["map"][:n_cases]), mc_vs_data_spec=rm(mc_spec, va["spec"][:n_cases]))
        for mode in ("lna", "sigma", "sigma_gauss"):
            for ks in ([None] if mode == "lna" else sorted({k_star, 51, 22})):
                sm = sp.StatModel(m, GP0_REF, mode=mode, k_star=ks, n_bins=m.nb)
                with torch.no_grad():
                    o = [sm(seeds[i:i + 5], idx[i:i + 5], ckpt=False) for i in range(0, n_cases, 5)]
                mp = torch.cat([q["map"] for q in o]); spc = torch.cat([q["spec"] for q in o])
                key = mode if mode == "lna" else f"{mode}_k{ks}"
                r[key] = dict(map_vs_mc=rm(mp, mc_map), spec_vs_mc=rm(spc, mc_spec),
                              map_vs_data=rm(mp, va["map"][:n_cases]), spec_vs_data=rm(spc, va["spec"][:n_cases]),
                              frac=float(torch.stack([q["frac"] for q in o]).mean()) if "frac" in o[0] else None,
                              finite=bool(torch.isfinite(mp).all() and torch.isfinite(spc).all()))
                print(f"[{tag}] {key}: map vs MC {r[key]['map_vs_mc']:.4f} (MC-MC {r['mc_mc_map']:.4f}) spec vs MC {r[key]['spec_vs_mc']:.4f} "
                      f"| vs data map {r[key]['map_vs_data']:.4f} spec {r[key]['spec_vs_data']:.4f} | top-32 var frac {r[key]['frac']}", flush=True)
        print(f"[{tag}] MC vs data: map {r['mc_vs_data_map']:.4f} spec {r['mc_vs_data_spec']:.4f}")
        res[tag] = r
    save("sigma_vs_mc", dict(k_star=k_star, shots=shots, n_cases=n_cases, results=res))


if __name__ == "__main__":
    what = sys.argv[1]
    t0 = time.time()
    if what == "fd":
        test_fd()
    elif what == "lna":
        test_lna()
    elif what == "lna_nocorr":
        test_lna(nocorr=True)
    elif what == "sigma":
        test_sigma(int(sys.argv[2]))
    print(f"done in {time.time()-t0:.0f}s")
