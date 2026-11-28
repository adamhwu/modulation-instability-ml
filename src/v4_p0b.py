"""v4 P0b: surprise and entropy along the fibre for v2 ABC seed 0 (10 val cases, no training).

    python src/v4_p0b.py
1. Step-doubling surprise at layer pairs (k, k+1), k = 0, 2, ..., 152: one double step (linear
   filters H_k H_{k+1}, Kerr phase (g_k + g_{k+1}) dz, both branch log-factors evaluated on the same
   field) against the two single layers.  Relative difference in the MI band (and full field).
2. DEL surprise: per-node relative |r_k|^2 (MI band) at spacing s = 1, 2, 4 (s dz midpoint
   Lagrangian on states k-s, k, k+s), fixed reference gamma*P0.
3. Entropy H_k = 1/2 log det(Sigma_k + eps I) of the MI-band field fluctuations (297 bins -> 594
   real dims) from 1,024 Monte Carlo shots, every 5th layer; dH/dz.
Writes results_v4/p0b_profiles.json and surprise_entropy_vs_z.png.
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C
from v4_common import V4, DEV
from data import Dataset
from train import draw_xi

Z_STAR_M = 27.5


def branch_logfac(m, j, Af):
    Ab = Af.index_select(-1, m.band_idx)
    x = F.layer_norm(torch.log(Ab.real ** 2 + Ab.imag ** 2 + 1e-8), (m.nb,))
    a, b = m.branches[j](x).chunk(2, -1)
    return torch.complex(m.cfg.b_amp * torch.tanh(a), b)


def layer(m, Af, k, H, g):
    Af = Af * H[k]
    A = torch.fft.ifft(Af, norm="ortho")
    A = A * torch.exp(1j * (g[:, k, None, None] * m.dz) * (A.real ** 2 + A.imag ** 2))
    Af = torch.fft.fft(A, norm="ortho")
    if k >= m.k_switch and len(m.branches):
        Af = m._branch(k - m.k_switch, Af)
    return Af


def double_layer(m, Af, k, H, g):
    Af = Af * H[k] * H[k + 1]
    A = torch.fft.ifft(Af, norm="ortho")
    A = A * torch.exp(1j * ((g[:, k] + g[:, k + 1])[:, None, None] * m.dz) * (A.real ** 2 + A.imag ** 2))
    Af = torch.fft.fft(A, norm="ortho")
    lf = 0
    for i in (k, k + 1):
        if i >= m.k_switch and len(m.branches):
            lf = lf + branch_logfac(m, i - m.k_switch, Af)
    if torch.is_tensor(lf):
        Ab = Af.index_select(-1, m.band_idx)
        Af = Af.index_copy(-1, m.band_idx, Ab * torch.exp(lf))
    return Af


@torch.no_grad()
def main():
    ds = Dataset()
    m, _ = C.load_abc("ABC_s0", ds)
    va = ds.torch_split("val", DEV)
    nc = 10
    seeds, idx = va["seeds"][:nc], va["idx"][:nc]
    N = m.cfg.N
    pd = m.pump_drift(idx)
    H = torch.exp(m.lin_logH()); g = m.gamma_eff()[None, :] * pd[:, None]
    band = m.band_idx
    K = m.K; dz_m = m.dz * 1000
    out = dict(model="results_v2 ABC_s0_best", n_cases=nc, dz_m=dz_m, K=K, z_star_m=Z_STAR_M)

    # ---------------- 1. step doubling ----------------
    gen = torch.Generator().manual_seed(11)
    xi = draw_xi(64, N, gen)
    zeta = xi[:, N].imag * math.sqrt(2.0)
    Af = m.input_field(seeds, xi[:, :N], zeta)
    rel_b, rel_f, zc = [], [], []
    for k in range(0, K - 1, 2):
        two = layer(m, layer(m, Af, k, H, g), k + 1, H, g)
        one = double_layer(m, Af, k, H, g)
        d = one - two
        rb = (d.index_select(-1, band).abs().pow(2).sum(-1) / two.index_select(-1, band).abs().pow(2).sum(-1)).sqrt().mean()
        rf = (d.abs().pow(2).sum(-1) / two.abs().pow(2).sum(-1)).sqrt().mean()
        rel_b.append(float(rb)); rel_f.append(float(rf)); zc.append((k + 1) * dz_m)
        Af = two
    out["step_doubling"] = dict(z_m=zc, rel_band=rel_b, rel_full=rel_f, pairs="(k,k+1), k=0,2,...,152; z = boundary between the two layers")
    print("step doubling rel_band min/median/max", min(rel_b), float(np.median(rel_b)), max(rel_b), flush=True)

    # ---------------- 2. DEL surprise ----------------
    xi = draw_xi(32, N, torch.Generator().manual_seed(12))
    o = m(seeds, idx, xi, n_traj=32, use_ckpt=False)
    U = o["U"]
    prof = {}
    with torch.enable_grad():
        for s in (1, 2, 4):
            ns = K // s
            Us = U[0:ns * s + 1:s].detach().requires_grad_(True)
            Kz = m.K_eff()[:ns * s].reshape(ns, s, -1).mean(1)
            gz = (C.GP0_REF * m.att * (1 + m.Bz @ m.gamma_corr))[:ns * s].reshape(ns, s).mean(1)
            h = torch.full((ns,), s * m.dz, dtype=m.rdtype, device=DEV)
            r, p = C.del_general(Us, h, Kz, gz, o["pd"], band, per_layer=True)
            prof[s] = dict(z_m=[(j + 1) * s * dz_m for j in range(len(p))], rel=p.detach().cpu().numpy().tolist(), total=float(r))
            print(f"DEL s={s}: total {float(r):.3e}", flush=True)
    out["del"] = {str(k): v for k, v in prof.items()}
    del U, o
    torch.cuda.empty_cache()

    # ---------------- 3. entropy ----------------
    S = 1024
    xi = draw_xi(S, N, torch.Generator().manual_seed(13))
    zeta = xi[:, N].imag * math.sqrt(2.0)
    every = 5
    ks = list(range(0, K + 1, every))
    if ks[-1] != K:
        ks.append(K)
    eps_box = [None]

    def ent(Hlin, gk, use_branch):
        Hs = np.zeros((nc, len(ks)))
        for c in range(nc):
            Af = m.input_field(seeds[c:c + 1], xi[:, :N], zeta)
            gc = gk[c:c + 1]
            for k in range(K + 1):
                if k in ks:
                    X = Af[0].index_select(-1, band)
                    Xr = torch.cat([X.real, X.imag], -1).double()
                    Xr = Xr - Xr.mean(0, keepdim=True)
                    Sig = Xr.T @ Xr / (S - 1)
                    if eps_box[0] is None:
                        eps_box[0] = 1e-2 * float(torch.diagonal(Sig).median())
                    Hs[c, ks.index(k)] = 0.5 * float(torch.linalg.slogdet(Sig + eps_box[0] * torch.eye(Sig.shape[0], dtype=Sig.dtype, device=DEV))[1])
                if k < K:
                    Af = Af * Hlin[k]
                    A = torch.fft.ifft(Af, norm="ortho")
                    A = A * torch.exp(1j * (gc[:, k, None, None] * m.dz) * (A.real ** 2 + A.imag ** 2))
                    Af = torch.fft.fft(A, norm="ortho")
                    if use_branch and k >= m.k_switch:
                        Af = m._branch(k - m.k_switch, Af)
        return Hs
    Hs = ent(H, g, True)
    eps = eps_box[0]
    H_nobranch = ent(H, g, False).mean(0)
    Hnom = torch.exp(1j * (m.Knom * m.dz).to(m.cdtype))[None].expand(K, -1)
    gnom = (m.gP0() * m.att)[None, :] * pd[:, None]
    H_nominal = ent(Hnom, gnom, False).mean(0)
    print("entropy, branches off:", np.round(H_nobranch, 1).tolist(), "| nominal physics:", np.round(H_nominal, 1).tolist(), flush=True)
    Hm = Hs.mean(0)
    zk = np.asarray(ks) * dz_m
    dH = np.diff(Hm) / np.diff(zk)
    zmid = 0.5 * (zk[1:] + zk[:-1])
    # regrowth layers: the two largest dH/dz values after z* (27.5 m), >= 10 layers apart
    # (the profile has one broad maximum; v4 assumption 70)
    peaks = []
    for i in np.argsort(-dH):
        if zmid[i] > Z_STAR_M and all(abs(zmid[i] - zmid[j]) >= 10 * dz_m for j in peaks):
            peaks.append(int(i))
        if len(peaks) == 2:
            break
    peak_layers = sorted(int(round(zmid[i] / dz_m)) for i in peaks)
    out["entropy"] = dict(layers=ks, z_m=zk.tolist(), H=Hm.tolist(), H_per_case=Hs.tolist(), eps=eps,
                          eps_rule="1e-2 x median input-noise variance per real dim", dHdz_z_m=zmid.tolist(),
                          dHdz_nats_per_m=dH.tolist(), regrow_layers=peak_layers, H_branches_off=H_nobranch.tolist(), H_nominal_physics=H_nominal.tolist(),
                          H_at_zstar=float(np.interp(Z_STAR_M, zk, Hm)))
    print("entropy H", np.round(Hm, 1).tolist(), "\nregrowth layers (dH/dz peaks after z*):", peak_layers, flush=True)
    C.jdump(out, os.path.join(V4, "p0b_profiles.json"))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(9, 13), sharex=True)
    sd = out["step_doubling"]
    ax[0].semilogy(sd["z_m"], sd["rel_band"], color="#3a6ea5", lw=2, label="MI band")
    ax[0].semilogy(sd["z_m"], sd["rel_full"], color="#999", lw=2, label="full field")
    ax[0].set_ylabel("step-doubling rel. difference"); ax[0].legend(frameon=False)
    ax[0].set_title("Surprise and entropy along the fibre (v2 ABC seed 0, 10 val cases)")
    for s, c in (("1", "#3a6ea5"), ("2", "#c76b29"), ("4", "#7a9a3a")):
        d = out["del"][s]
        ax[1].semilogy(d["z_m"], d["rel"], color=c, lw=2, label=f"DEL residual, spacing {s} dz")
    ax[1].set_ylabel("relative |r_k|^2 (MI band)"); ax[1].legend(frameon=False)
    e = out["entropy"]
    ax[2].plot(e["z_m"], e["H"], "o-", color="#333", ms=3, lw=2, label="as trained")
    if "H_branches_off" in e:
        ax[2].plot(e["z_m"], e["H_branches_off"], "--", color="#3a6ea5", lw=2, label="learned branches off")
        ax[2].plot(e["z_m"], e["H_nominal_physics"], ":", color="#7a9a3a", lw=2, label="nominal physics (no corrections)")
    ax[2].set_ylabel("entropy (nats, MI band)"); ax[2].legend(frameon=False)
    ax[3].plot(e["dHdz_z_m"], e["dHdz_nats_per_m"], color="#c76b29", lw=2, label="dH/dz (as trained)")
    for L in e["regrow_layers"]:
        ax[3].axvline(L * out["dz_m"], color="#c76b29", ls=":", lw=1)
    ax[3].set_ylabel("dH/dz (nats/m)"); ax[3].legend(frameon=False)
    for a in ax:
        a.axvline(out["z_star_m"], color="k", ls="--", lw=1)
    ax[3].annotate("z* = 27.5 m", (out["z_star_m"], ax[3].get_ylim()[1]), xytext=(4, -12), textcoords="offset points", fontsize=8)
    ax[3].set_xlabel("z (m)")
    fig.tight_layout(); fig.savefig(os.path.join(V4, "surprise_entropy_vs_z.png"), dpi=120)


if __name__ == "__main__":
    main()
