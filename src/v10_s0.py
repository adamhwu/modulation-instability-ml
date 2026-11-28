"""v10 S0 (no training): do the current routes matter, and where along the fibre is the surprise?

1. Route ablation on v9 L1_s0, V9F_s1, V9F_s2 (and J_s0, the v10 starting point): val (70 non-band
   cases, 1,024 shots) with each route dropped (a) from the pool only (pool weights renormalised) and
   (b) from the pool AND the gate communication at the sync points (the route no longer exists).
2. Surprise maps on L1_s0 per R3 segment (20 x 19.25 m) x 8 bands of the MI band, routes run
   standalone (no gates):
     (a) relative DEL residual of the coarse route R3 along its own trajectory (per node, per band);
     (b) R3-R1 disagreement: local = one coarse step vs the fine sub-steps of the same segment, both
         from the fine route's state at the segment start; accumulated = standalone trajectories;
     (c) local benefit of the fine route: R3 run alone, at segment k and band b its step is replaced by
         the fine route's step (from R3's own state, band-limited, energy-conserving) and the val error
         (spectrum + map RMSE of R3 alone) change is measured, same noise draw throughout.
   Spearman rank correlations between them over the 160 cells.
3. Split point z_s: two-region change point of the better surprise profile along z (default 135 m).
Writes results_v10/s0.json, route_ablation.png, surprise_maps.png.  Val only.
"""
import os, sys, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v9_common as C9
import train_v5 as T
import train_v6 as T6
from v5_common import DEV, ROOT

V10 = os.path.join(ROOT, "results_v10")
NS, NBAND = 20, 8
INK, MUTED, BLUE, GREY, RED, ORANGE = "#1f2430", "#6b7280", "#3b6fb6", "#9aa3af", "#b4472f", "#c9772b"


def band_groups(base, nb=NBAND):
    """Split the MI-band bins into 8 contiguous groups by wavelength (index into band_idx)."""
    lam = base.lam_np[base.band_idx.cpu().numpy()]
    order = np.argsort(lam)
    groups = np.array_split(order, nb)
    edges = [float(lam[g].min()) for g in groups] + [float(lam[groups[-1]].max())]
    return [torch.as_tensor(np.sort(g), device=DEV) for g in groups], edges


def start(model, seeds, idx, bank):
    base, N = model.base, model.cfg.N
    model._line, model._z = None, None
    xi = bank["xi"]
    pd = base.pump_drift(idx)
    A0 = base.input_field(seeds, xi[:, :N], xi[:, N].imag * math.sqrt(2.0))
    ops = [rt.ops(model, pd) for rt in model.routes]
    return A0, ops, pd, xi


def seg(model, r, x, s, ops):
    a, b = model.routes[r].seg_ranges[s]
    for j in range(a, b):
        x = model._sub(r, x, j, ops[r]["Hh"], ops[r]["gdz"])
    return x


def run_routes(model, seeds, idx, bank, active, gates=True):
    A0, ops, pd, xi = start(model, seeds, idx, bank)
    states = {r: A0 for r in active}
    g = model.gates()
    for s in range(NS):
        for r in active:
            states[r] = seg(model, r, states[r], s, ops)
        if gates and g is not None and len(active) > 1:
            states = {r: states[r] + g[r, s] * (sum(states[q] for q in active if q != r) / (len(active) - 1) - states[r]) for r in active}
    return states, xi


@torch.no_grad()
def predict(model, seeds, idx, shots, seed, active, gates=True, B=8):
    bank = model.draw_bank(shots, torch.Generator().manual_seed(seed))
    w = torch.softmax(model.pool_logits[active], 0)
    S_, M_ = [], []
    for i in range(0, seeds.shape[0], B):
        st, xi = run_routes(model, seeds[i:i + B], idx[i:i + B], bank, active, gates)
        mean, rmap = T6.pooled_stats([model._detect(st[r], idx[i:i + B], xi) for r in active], w)
        S_.append((mean + model.base.bg).float().cpu()); M_.append(rmap.float().cpu())
    return torch.cat(S_).numpy(), torch.cat(M_).numpy()


def del_map(U, h, Kz, gref, pd, band, groups):
    """Relative DEL residual per interior node and band: (n-1, 8)."""
    U = U.detach().requires_grad_(True)
    a, b = U[:-1], U[1:]
    mid = 0.5 * (a + b)
    kin = -(torch.conj(a) * b).imag.sum(-1)
    Hlin = -(Kz[:, None, None, :] * (mid.real ** 2 + mid.imag ** 2)).sum(-1)
    mt = torch.fft.ifft(mid, norm="ortho")
    g = gref[:, None] * pd[None, :]
    Hnl = -0.5 * g[:, :, None] * ((mt.real ** 2 + mt.imag ** 2) ** 2).sum(-1)
    Ld = kin - h[:, None, None] * (Hlin + Hnl)
    grad = torch.autograd.grad(Ld.sum(), U)[0]
    hm = 0.5 * (h[:-1] + h[1:])
    DEL = (0.5 * grad[1:-1] / hm[:, None, None, None]).index_select(-1, band)
    dU = (U[2:] - U[:-2]).index_select(-1, band) / (2 * hm[:, None, None, None])
    out = torch.stack([(DEL[..., gi].abs() ** 2).mean((1, 2, 3)) / ((dU[..., gi].abs() ** 2).mean((1, 2, 3)) + 1e-30) for gi in groups], 1)
    return out.detach()


def bandpow(x, band, groups):
    xb = x.index_select(-1, band)
    p = xb.real ** 2 + xb.imag ** 2
    return torch.stack([p[..., gi].sum(-1) for gi in groups], -1)          # (..., 8)


def rmse_err(ps, pm, tgt_s, tgt_m):
    return float(np.sqrt(((ps - tgt_s) ** 2).mean())), float(np.sqrt(((pm - tgt_m) ** 2).mean()))


def main():
    t0 = time.time()
    D = C.V5Data(); va = D.torch("val_nb"); van = {k: va[k].cpu().numpy() for k in ("spec", "map")}; mean = D.train_mean("train")
    out = dict(ablation={})
    path = os.path.join(V10, "s0.json")
    if os.path.exists(path):
        out = json.load(open(path, encoding="utf-8"))
    # ------------------------------------------------------------------ 1. route ablation
    configs = [("all", [0, 1, 2], True)] + [(f"pool without R{q + 1}", [r for r in range(3) if r != q], None) for q in range(3)] + \
              [(f"remove R{q + 1}", [r for r in range(3) if r != q], True) for q in range(3)] + [("R1 alone", [0], True), ("R2 alone", [1], True)]
    for name in ("L1_s0", "V9F_s1", "V9F_s2", "J_s0"):
        if name in out["ablation"]:
            continue
        model, _ = C9.load_run(name, D)
        with torch.no_grad():                                                        # check: the per-route loop reproduces the model's own forward
            o = model(va["seeds"][:2], va["idx"][:2], model.draw_bank(64, torch.Generator().manual_seed(5)), use_ckpt=False)
            ps_, pm_ = predict(model, va["seeds"][:2], va["idx"][:2], 64, 5, [0, 1, 2])
            chk = float(np.abs(pm_ - o["map"].float().cpu().numpy()).max())
        rec = dict(check_max_abs_map_diff=chk, pool_w=torch.softmax(model.pool_logits, 0).tolist(), configs={})
        for cname, act, gates in configs:
            if gates is None:                                                        # pool-only drop: all routes propagate and talk, one is left out of the pool
                st_s, st_m = [], []
                bank = model.draw_bank(1024, torch.Generator().manual_seed(2024))
                w = torch.softmax(model.pool_logits[act], 0)
                with torch.no_grad():
                    for i in range(0, 70, 8):
                        st, xi = run_routes(model, va["seeds"][i:i + 8], va["idx"][i:i + 8], bank, [0, 1, 2], True)
                        m_, r_ = T6.pooled_stats([model._detect(st[r], va["idx"][i:i + 8], xi) for r in act], w)
                        st_s.append((m_ + model.base.bg).float().cpu()); st_m.append(r_.float().cpu())
                ps, pm = torch.cat(st_s).numpy(), torch.cat(st_m).numpy()
            else:
                ps, pm = predict(model, va["seeds"], va["idx"], 1024, 2024, act, gates)
            m, _ = C9.metrics(ps, pm, van, mean)
            rec["configs"][cname] = {k: m[k] for k in ("spec_rmse", "map_rmse", "map_skill", "spec_skill", "al_spec_rmse", "al_map_rmse", "pattern_corr", "map_valid_frac")}
            print(f"[{name}] {cname:22s} spec {m['spec_rmse']:.4f} map {m['map_rmse']:.4f} skill {m['map_skill']:+.4f} pattern {m['pattern_corr']:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        print(f"[{name}] check (route loop vs model forward, max |map diff| at 64 shots): {chk:.2e}", flush=True)
        out["ablation"][name] = rec
        C.jdump(out, path)
        del model; torch.cuda.empty_cache()
    # ------------------------------------------------------------------ 2. surprise maps on L1_s0
    if "surprise" not in out:
        model, _ = C9.load_run("L1_s0", D)
        base = model.base; band = base.band_idx
        groups, edges = band_groups(base)
        rF, rG = model.routes[0], model.routes[2]
        assert rG.K == NS and all(b - a == 1 for a, b in rG.seg_ranges)
        acc = dict(del_=torch.zeros(NS - 1, NBAND, device=DEV), loc=torch.zeros(NS, NBAND, device=DEV), accu=torch.zeros(NS, NBAND, device=DEV))
        ent, fluc = torch.zeros(NS + 1, device=DEV), torch.zeros(NS + 1, device=DEV)
        nb_ = 0
        bank = model.draw_bank(128, torch.Generator().manual_seed(77))
        for i in range(0, 70, 10):
            sd_, ix_ = va["seeds"][i:i + 10], va["idx"][i:i + 10]
            with torch.no_grad():
                A0, ops, pd, xi = start(model, sd_, ix_, bank)
                u1, xg = [A0], [A0]
                for s in range(NS):
                    u1.append(seg(model, 0, u1[-1], s, ops)); xg.append(seg(model, 2, xg[-1], s, ops))
                for s in range(NS):
                    f_ = seg(model, 0, u1[s], s, ops); c_ = seg(model, 2, u1[s], s, ops)
                    pf_, pd_ = bandpow(f_, band, groups), bandpow(f_ - c_, band, groups)
                    acc["loc"][s] += (pd_ / pf_.clamp_min(1e-30)).mean((0, 1))
                    pa_, pdd = bandpow(u1[s + 1], band, groups), bandpow(u1[s + 1] - xg[s + 1], band, groups)
                    acc["accu"][s] += (pdd / pa_.clamp_min(1e-30)).mean((0, 1))
                for s in range(NS + 1):
                    p = bandpow(u1[s], band, groups)                                   # (B, S, 8)
                    pm_ = p.mean(1)
                    q = pm_ / pm_.sum(-1, keepdim=True)
                    ent[s] += (-(q * torch.log(q + 1e-30)).sum(-1)).mean()
                    fluc[s] += (p.std(1) / p.mean(1).clamp_min(1e-30)).mean()
            Kz = ops[2]["Keff"] + rG.dl_curve(base)[None, :]
            gz = ops[2]["gref"] * (1 + rG.dl_d)
            h = torch.full((NS,), rG.dz, dtype=base.rdtype, device=DEV)
            U = torch.stack([x[:, :64] for x in xg], 0)
            acc["del_"] += del_map(U, h.detach(), Kz.detach(), gz.detach(), pd.detach(), band, groups)
            nb_ += 1
            print(f"surprise batch {i // 10 + 1}/7 ({(time.time() - t0) / 60:.1f} min)", flush=True)
        for k in acc:
            acc[k] = (acc[k] / nb_).cpu().numpy()
        ent, fluc = (ent / nb_).cpu().numpy(), (fluc / nb_).cpu().numpy()
        # DEL per segment = mean of its two end nodes (first / last segment: the one node)
        dn = acc["del_"]
        dseg = np.stack([dn[0]] + [0.5 * (dn[s - 1] + dn[s]) for s in range(1, NS - 1)] + [dn[-1]], 0)
        # (c) local benefit, 512 shots, the same noise draw for every cell
        bank = model.draw_bank(512, torch.Generator().manual_seed(2024))
        err = np.zeros((NS, NBAND, 2)); base_err = np.zeros(2); ncase = 0
        for i in range(0, 70, 10):
            sd_, ix_ = va["seeds"][i:i + 10], va["idx"][i:i + 10]
            ts, tm = va["spec"][i:i + 10], va["map"][i:i + 10]
            nc = sd_.shape[0]
            with torch.no_grad():
                A0, ops, pd, xi = start(model, sd_, ix_, bank)
                xg = [A0]
                for s in range(NS):
                    xg.append(seg(model, 2, xg[-1], s, ops))

                def score(x):
                    ms, mm = T.shot_stats(model._detect(x, ix_, xi))
                    return float(((ms + base.bg - ts) ** 2).mean(1).sum()), float(((mm - tm) ** 2).mean((1, 2)).sum())
                e0 = score(xg[-1]); base_err += e0
                for s in range(NS):
                    dlt = seg(model, 0, xg[s], s, ops) - xg[s + 1]
                    for b in range(NBAND):
                        bi = band.index_select(0, groups[b])
                        y = xg[s + 1].index_copy(-1, bi, xg[s + 1].index_select(-1, bi) + dlt.index_select(-1, bi))
                        y = y * torch.sqrt((xg[s + 1].abs() ** 2).sum(-1, keepdim=True) / (y.abs() ** 2).sum(-1, keepdim=True).clamp_min(1e-30))
                        for s2 in range(s + 1, NS):
                            y = seg(model, 2, y, s2, ops)
                        e = score(y)
                        err[s, b] += np.array(e) - np.array(e0)
            ncase += nc
            print(f"benefit batch {i // 10 + 1}/7 ({(time.time() - t0) / 60:.1f} min)", flush=True)
        n_spec, n_map = ncase, ncase
        bs, bm = np.sqrt(base_err[0] / n_spec), np.sqrt(base_err[1] / n_map)
        ben_spec = -(err[..., 0] / n_spec) / (2 * bs)                                  # d(RMSE) ~ d(MSE) / (2 RMSE); positive = fine step helps
        ben_map = -(err[..., 1] / n_map) / (2 * bm)
        benefit = ben_spec + ben_map
        sig = dict(del_coarse=dseg, disagree_local=acc["loc"], disagree_accum=acc["accu"], benefit=benefit)
        rho = {}
        for a in ("del_coarse", "disagree_local", "disagree_accum"):
            rho[a] = dict(vs_benefit=float(spearmanr(sig[a].ravel(), benefit.ravel())[0]),
                          vs_benefit_by_segment=float(spearmanr(sig[a].sum(1), benefit.sum(1))[0]))
        rho["del_vs_local"] = float(spearmanr(dseg.ravel(), acc["loc"].ravel())[0])
        best = max(("del_coarse", "disagree_local"), key=lambda a: rho[a]["vs_benefit"])
        # 3. split point: two-region change point of log(best signal summed over bands) along z
        prof = np.log(sig[best].sum(1) + 1e-30)
        cand = []
        for k in range(2, NS - 2):
            a_, b_ = prof[:k], prof[k:]
            cand.append((((a_ - a_.mean()) ** 2).sum() + ((b_ - b_.mean()) ** 2).sum(), k, b_.mean() - a_.mean()))
        sse, ks, contrast = min(cand)
        tot = ((prof - prof.mean()) ** 2).sum()
        r2 = 1 - sse / max(tot, 1e-30)
        L = model.cfg.L * 1000
        clear = contrast > math.log(1.5) and r2 > 0.3
        zs = ks * L / NS if clear else 135.0
        out["surprise"] = dict(signals={k: v.tolist() for k, v in sig.items()}, benefit_spec=ben_spec.tolist(), benefit_map=ben_map.tolist(),
                               r3_alone_val=dict(spec_rmse=bs, map_rmse=bm), rank_corr=rho, best_signal=best, band_edges_nm=edges,
                               entropy=ent.tolist(), fluctuation=fluc.tolist(), seg_m=L / NS,
                               split=dict(z_s_m=zs, change_point_segment=int(ks), contrast_log=float(contrast), r2=float(r2), clear=bool(clear)))
        C.jdump(out, path)
        print(f"rank correlations: {json.dumps(rho)}\nbest signal {best}; split: segment {ks} ({ks * L / NS:.1f} m), contrast {contrast:.2f}, R2 {r2:.2f} -> z_s = {zs:.1f} m", flush=True)
    plots(out)
    print(f"S0 done in {(time.time() - t0) / 60:.1f} min", flush=True)


def plots(out):
    # route ablation
    names = list(out["ablation"])
    cn = ["all", "pool without R1", "pool without R2", "pool without R3", "remove R1", "remove R2", "remove R3", "R1 alone", "R2 alone"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    cols = [BLUE, ORANGE, GREY, "#6b8e5a"]
    x = np.arange(len(cn)); w = 0.8 / len(names)
    for ax, key, ttl in ((axs[0], "map_skill", "val map skill"), (axs[1], "spec_rmse", "val spectrum RMSE")):
        for i, n in enumerate(names):
            v = [out["ablation"][n]["configs"][c][key] for c in cn]
            ax.bar(x + (i - (len(names) - 1) / 2) * w, v, w, color=cols[i % 4], label=n)
        ax.set_xticks(x); ax.set_xticklabels(cn, rotation=35, ha="right", fontsize=8); ax.set_title(ttl, fontsize=9.5, loc="left", color=INK)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(labelsize=8, colors=MUTED); ax.grid(axis="y", color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
        if key == "map_skill":
            ax.set_ylim(min(-0.1, min(out["ablation"][n]["configs"][c][key] for n in names for c in cn) - 0.02), None)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Route ablation: each v9 model with one route dropped from the pool only, or removed completely (70 val cases, 1,024 shots)", fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(V10, "route_ablation.png"), dpi=150); plt.close(fig)
    if "surprise" not in out:
        return
    S = out["surprise"]; sig = {k: np.array(v) for k, v in S["signals"].items()}
    fig, axs = plt.subplots(1, 5, figsize=(19, 4.2))
    seg_m = S["seg_m"]
    ext = [0, NS * seg_m, NBAND - 0.5, -0.5]
    for ax, (k, ttl, lg) in zip(axs, (("del_coarse", "(a) coarse-route DEL residual (log10)", True), ("disagree_local", "(b) local R3-R1 disagreement (log10)", True),
                                       ("disagree_accum", "(b') accumulated disagreement (log10)", True), ("benefit", "(c) local benefit of the fine step", False))):
        v = np.log10(sig[k] + 1e-12) if lg else sig[k]
        kw = dict(cmap="viridis") if lg else dict(cmap="RdBu_r", vmin=-np.abs(v).max(), vmax=np.abs(v).max())
        im = ax.imshow(v.T, aspect="auto", extent=ext, **kw)
        ax.set_title(ttl, fontsize=9, loc="left", color=INK); ax.set_xlabel("position along the fibre (m)", fontsize=8)
        ax.set_yticks(range(NBAND)); ax.set_yticklabels([f"{S['band_edges_nm'][b]:.1f}" for b in range(NBAND)], fontsize=7)
        ax.axvline(S["split"]["z_s_m"], color=RED, lw=1.2, ls="--")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
    axs[0].set_ylabel("band (lower edge, nm)", fontsize=8)
    ax = axs[4]
    z = np.arange(NS + 1) * seg_m
    ax.plot(z, S["entropy"], color=BLUE, lw=1.8, label="spectral entropy of the band power")
    ax2 = ax.twinx(); ax2.plot(z, S["fluctuation"], color=ORANGE, lw=1.8, label="shot-to-shot fluctuation")
    ax.axvline(S["split"]["z_s_m"], color=RED, lw=1.2, ls="--")
    ax.set_title("fine route along the fibre", fontsize=9, loc="left", color=INK); ax.set_xlabel("position (m)", fontsize=8)
    ax.tick_params(labelsize=7); ax2.tick_params(labelsize=7)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper left")
    rc = S["rank_corr"]
    fig.suptitle(f"Surprise along the fibre (L1, R3 = coarse 20 x {seg_m:.2f} m, R1 = fine). Rank correlation with the local benefit: DEL {rc['del_coarse']['vs_benefit']:+.2f}, "
                 f"local disagreement {rc['disagree_local']['vs_benefit']:+.2f}, accumulated {rc['disagree_accum']['vs_benefit']:+.2f}. Dashed: z_s = {S['split']['z_s_m']:.0f} m",
                 fontsize=9.5, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(os.path.join(V10, "surprise_maps.png"), dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
