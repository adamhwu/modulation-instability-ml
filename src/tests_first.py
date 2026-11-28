"""FIRST checks: energy conservation, float32 vs float64, dz convergence, DEL check,
timing / memory benchmark.  Writes results/first_checks.json."""
import os, sys, json, time, math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig, shot_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "first_checks.json")
dev = "cuda"
torch.manual_seed(0)


def get_seeds_and_wl():
    try:
        from data import Dataset
        ds = Dataset()
        s = ds.splits["train"]
        return s["seeds"][:8], ds.wl, s["spec"][:8], s["map"][:8], s["idx"][:8]
    except Exception as e:  # data not ready yet
        print("data not available, using synthetic seeds:", e)
        seeds = np.array([[1560.0, 1563.0, 0.5, 1.0]] * 8)
        seeds[:, 0] += np.linspace(0, 4, 8)
        return seeds, np.linspace(1556, 1566, 82), None, None, np.arange(8)


def draw_xi(M, N, dtype=torch.complex64, gen=None):
    re = torch.randn(M, N, generator=gen, dtype=torch.float64)
    im = torch.randn(M, N, generator=gen, dtype=torch.float64)
    return (torch.complex(re, im) / math.sqrt(2)).to(dtype).to(dev)


def main():
    res = {}
    seeds, wl, spec, maps, idx = get_seeds_and_wl()
    cfg = PhysConfig()
    seeds_t = torch.tensor(seeds, dtype=torch.float32, device=dev)
    idx_t = torch.tensor(np.asarray(idx), dtype=torch.float32, device=dev)

    # ---------------- 1. energy conservation (loss off, noise off) -------------
    for var in ("A", "B", "C"):
        m = MIModel(cfg, wl, variant=var, device=dev)
        with torch.no_grad():
            m.noise_db.fill_(-400.0)
            xi = draw_xi(4, cfg.N)
            A0 = m.input_field(seeds_t[:2], xi)
            Af, traj, _ = m.propagate(A0, n_traj=4, use_ckpt=False)
            E0 = (A0.abs() ** 2).sum(-1).double()
            E = (traj.abs() ** 2).sum(-1).double()   # (K,B,S)
            rel = ((E - E0[None]) / E0[None]).abs().max().item()
            relout = ((Af.abs() ** 2).sum(-1).double() / E0 - 1).abs().max().item()
        res[f"energy_rel_err_max_{var}"] = rel
        res[f"energy_rel_err_out_{var}"] = relout
        print(f"[energy] variant {var}: max rel energy drift over layers {rel:.2e}, output {relout:.2e}")
    # also check B/C at init equal A output
    with torch.no_grad():
        outs = {}
        xi = draw_xi(16, cfg.N, gen=torch.Generator().manual_seed(1))
        for var in ("A", "B", "C"):
            m = MIModel(cfg, wl, variant=var, device=dev)
            outs[var] = m(seeds_t[:2], idx_t[:2], xi, use_ckpt=False)
        for var in ("B", "C"):
            d = (outs[var]["spec"] - outs["A"]["spec"]).abs().max().item() / outs["A"]["spec"].abs().max().item()
            res[f"init_equal_A_{var}"] = d
            print(f"[init] variant {var} vs A max rel spec diff {d:.2e}")

    # ---------------- 2. float32 vs float64 maps ----------------------------
    M = 256
    nc = 4
    g = torch.Generator().manual_seed(123)
    xi64 = draw_xi(M, cfg.N, torch.complex128, gen=g)
    xi64b = draw_xi(M, cfg.N, torch.complex128, gen=g)
    m32 = MIModel(cfg, wl, variant="A", device=dev)
    m64 = MIModel(cfg, wl, variant="A", device=dev, rdtype=torch.float64).double()
    with torch.no_grad():
        o32 = m32(seeds_t[:nc], idx_t[:nc], xi64.to(torch.complex64), use_ckpt=False)
        o32b = m32(seeds_t[:nc], idx_t[:nc], xi64b.to(torch.complex64), use_ckpt=False)
        o64 = m64(seeds_t[:nc].double(), idx_t[:nc].double(), xi64, use_ckpt=False)
    rm = lambda a, b: torch.sqrt(((a.double() - b.double()) ** 2).mean()).item()
    res["map_rmse_f32_vs_f64"] = rm(o32["map"], o64["map"])
    res["map_rmse_sampling_noise_256shots"] = rm(o32["map"], o32b["map"])
    res["spec_relrmse_f32_vs_f64"] = rm(o32["spec"], o64["spec"]) / o64["spec"].abs().mean().item()
    res["spec_relrmse_sampling"] = rm(o32["spec"], o32b["spec"]) / o64["spec"].abs().mean().item()
    print(f"[precision] map RMSE f32 vs f64 {res['map_rmse_f32_vs_f64']:.2e}  vs sampling noise "
          f"(2 noise draws) {res['map_rmse_sampling_noise_256shots']:.2e}")
    print(f"[precision] spec rel RMSE f32 vs f64 {res['spec_relrmse_f32_vs_f64']:.2e} vs sampling {res['spec_relrmse_sampling']:.2e}")

    # ---------------- 3. dz convergence (f32, same noise) ---------------------
    conv = {}
    ref = None
    for nl in (616, 308, 154, 77):
        c2 = PhysConfig(n_layers=nl)
        mm = MIModel(c2, wl, variant="A", device=dev)
        with torch.no_grad():
            o = mm(seeds_t[:nc], idx_t[:nc], xi64.to(torch.complex64), use_ckpt=False)
        if ref is None:
            ref = o
        conv[nl] = dict(dz_m=385 / nl, map_rmse_vs_616=rm(o["map"], ref["map"]),
                        spec_rel_vs_616=rm(o["spec"], ref["spec"]) / ref["spec"].abs().mean().item())
        print(f"[dz] {nl} layers (dz={385/nl:.2f} m): map RMSE vs finest {conv[nl]['map_rmse_vs_616']:.3e}, "
              f"spec rel {conv[nl]['spec_rel_vs_616']:.3e}")
    res["dz_convergence"] = conv

    # ---------------- 4. DEL residual autograd vs analytic --------------------
    mc = MIModel(cfg, wl, variant="C", device=dev)
    xi = draw_xi(8, cfg.N)
    o = mc(seeds_t[:2], idx_t[:2], xi, n_traj=8, use_ckpt=True)
    pen, DEL = mc.del_residual(o["U"])
    DELa = mc.del_residual_analytic(o["U"])
    agree = ((DEL - DELa).abs().max() / DELa.abs().max()).item()
    res["del_autograd_vs_analytic_relmax"] = agree
    res["del_rel_penalty_nominal"] = pen.item()
    # per-frequency structure: fraction of residual power inside MI band
    band = mc.band_idx
    pw = (DEL.abs() ** 2).mean((0, 1, 2))
    res["del_power_frac_in_band"] = (pw[band].sum() / pw.sum()).item()
    print(f"[DEL] autograd vs analytic rel max diff {agree:.2e}; nominal relative DEL penalty {pen.item():.3e}; "
          f"in-band fraction {res['del_power_frac_in_band']:.3f}")
    # check gradient flows to params through DEL
    pen.backward()
    print("[DEL] grad norms: c_wr", mc.c_wr.grad.norm().item(), "gamma_corr", mc.gamma_corr.grad.norm().item())

    # ---------------- 5. timing / memory benchmark ------------------------------
    bench = {}
    xi = draw_xi(256, cfg.N)
    tgt_spec = torch.rand(32, 82, device=dev)
    tgt_map = torch.rand(32, 82, 82, device=dev)
    for var in ("A", "B", "C"):
        mm = MIModel(cfg, wl, variant=var, device=dev)
        opt = torch.optim.Adam(mm.parameters(), lr=1e-3)
        bench[var] = {}
        for B in (1, 4, 8, 16, 32):
            sb = seeds_t[torch.arange(B) % len(seeds_t)]
            ib = idx_t[torch.arange(B) % len(idx_t)]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                times = []
                for it in range(4):
                    torch.cuda.synchronize(); t0 = time.time()
                    ntr = cfg.n_traj_shots if var == "C" else 0
                    o = mm(sb, ib, xi, n_traj=ntr)
                    loss = torch.sqrt(((o["spec"] - tgt_spec[:B]) ** 2).mean()) + torch.sqrt(((o["map"] - tgt_map[:B]) ** 2).mean())
                    if var == "C":
                        loss = loss + 0.1 * mm.del_residual(o["U"])[0]
                    opt.zero_grad(); loss.backward(); opt.step()
                    torch.cuda.synchronize(); times.append(time.time() - t0)
                t = float(np.median(times[1:]))
                mem = torch.cuda.max_memory_allocated() / 2 ** 30
                bench[var][B] = dict(step_s=t, s_per_case=t / B, peak_GB=mem)
                print(f"[bench] {var} B={B:2d}: {t:.3f} s/step  {t/B*1000:.1f} ms/case  peak {mem:.2f} GB")
            except torch.cuda.OutOfMemoryError:
                bench[var][B] = "OOM"
                print(f"[bench] {var} B={B}: OOM")
                break
            del o, loss
    # eval forward speed (no grad)
    mm = MIModel(cfg, wl, variant="A", device=dev)
    with torch.no_grad():
        xi1k = draw_xi(1024, cfg.N)
        for B in (2, 4, 8):
            sb = seeds_t[torch.arange(B) % len(seeds_t)]
            ib = idx_t[torch.arange(B) % len(idx_t)]
            torch.cuda.synchronize(); t0 = time.time()
            mm(sb, ib, xi1k, use_ckpt=False)
            torch.cuda.synchronize()
            bench[f"eval_1024shots_B{B}"] = time.time() - t0
            print(f"[bench] eval 1024 shots B={B}: {time.time()-t0:.3f}s")
    res["benchmark"] = bench
    res["gpu"] = torch.cuda.get_device_name(0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print("saved", OUT)


if __name__ == "__main__":
    main()
