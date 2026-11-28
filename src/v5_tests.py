"""v5 code checks (CPU is fine: MI_DEV=cpu python src/v5_tests.py).

1. The batched joint-step forward equals the per-route loop (same parameters, same noise) for
   arms b2, d, e: spectra, maps, consistency residuals and DEL trajectories.
2. Gradient routing: the consistency penalty and the coarse routes' DEL send NO gradient to the
   shared calibration parameters, and the consistency sends none to R1's own parameters.
3. With every correction at zero and gates off, each route's sub-step chain reproduces a plain
   Strang split-step solver at its own spacing; routes agree with each other as h -> smaller
   (R2 closer to R1 than R3 is).
"""
import os, sys, math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import train_v5 as T
from v5_common import DEV


def perturb(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            k = n.split(".")[-1]
            if k in ("bW2", "bb2"):
                p.add_(0.05 * torch.randn(p.shape, generator=g).to(p.device))
            elif k in ("c_wr", "c_wi"):
                p.add_(0.002 * torch.randn(p.shape, generator=g).to(p.device))
            elif k in ("disp_corr", "gamma_corr", "c_rho", "dl_c", "dl_d") and p.requires_grad:
                p.add_(0.02 * torch.randn(p.shape, generator=g).to(p.device))
            elif k == "gate_theta" and p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=g).to(p.device))
            elif k == "out_logits":
                p.add_(torch.randn(p.shape, generator=g).to(p.device))
        model.base.noise_db.fill_(-40.0)


def main():
    D = C.V5Data()
    va = D.torch("val_nb")
    seeds, idx = va["seeds"][:2], va["idx"][:2]
    ok = True
    for arm in ("b2", "d", "e", "b1"):
        torch.manual_seed(0)
        model = T.build(arm, D)
        perturb(model)
        bank = model.draw_bank(8, torch.Generator().manual_seed(1))
        outs = []
        for joint in (True, False):
            model.joint = joint
            with torch.no_grad():
                outs.append(model(seeds, idx, bank, n_traj=4, use_ckpt=False))
        a, b = outs
        errs = dict(spec=float((a["spec"] - b["spec"]).abs().max()), map=float((a["map"] - b["map"]).abs().max()),
                    cons=float((a["cons"] - b["cons"]).abs().max() / b["cons"].abs().max()),
                    U=max(float((ua - ub).abs().max() / ub.abs().max()) for ua, ub in zip(a["U"], b["U"])),
                    shapes=[tuple(u.shape) for u in a["U"]] == [tuple(u.shape) for u in b["U"]])
        good = errs["spec"] < 1e-4 and errs["map"] < 2e-3 and errs["cons"] < 1e-3 and errs["U"] < 1e-3 and errs["shapes"]
        ok &= good
        print(f"[1] arm {arm}: joint vs loop {errs} -> {'OK' if good else 'MISMATCH'}", flush=True)
        if arm == "b2":
            model.joint = True
            o = model(seeds, idx, bank, n_traj=4, use_ckpt=False)
            dels = model.del_terms(o)
            shared = [p for p in model.base.parameters() if p.requires_grad]
            r1 = [p for n, p in model.named_parameters() if n.startswith("psets.0.") and p.requires_grad]
            r3 = [p for n, p in model.named_parameters() if n.startswith("psets.2.") and p.requires_grad]
            r2 = [p for n, p in model.named_parameters() if n.startswith("psets.1.") and p.requires_grad]

            def gn(loss, ps):
                gs = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
                return math.sqrt(sum(float((g_ ** 2).sum()) for g_ in gs if g_ is not None))
            lc = o["cons"].mean(0).sum()
            res = dict(cons_to_shared=gn(lc, shared), cons_to_R1=gn(lc, r1), cons_to_R2=gn(lc, r2), cons_to_R3=gn(lc, r3), delR3_to_shared=gn(dels[2], shared),
                       delR3_to_R2=gn(dels[2], r2), delR2_to_R1=gn(dels[1], r1),
                       delR1_to_shared=gn(dels[0], shared), data_to_shared=gn(((o["spec"] - va["spec"][:2]) ** 2).mean(), shared))
            good = (res["cons_to_shared"] == 0 and res["cons_to_R1"] == 0 and res["cons_to_R2"] == 0 and res["cons_to_R3"] > 0 and res["delR3_to_shared"] == 0
                    and res["delR3_to_R2"] == 0 and res["delR2_to_R1"] == 0 and res["data_to_shared"] > 0)
            ok &= good
            print(f"[2] gradient routing {res} -> {'OK' if good else 'WRONG'}", flush=True)
        del model
    # ---- 3. nominal physics: routes vs a plain reference solver
    torch.manual_seed(0)
    model = T.build("b1", D)
    with torch.no_grad():
        model.base.noise_db.fill_(-40.0)
        bank = model.draw_bank(4, torch.Generator().manual_seed(2))
        o = model(seeds, idx, bank, use_ckpt=False, fields_only=True)
        base = model.base; N = model.cfg.N; xi = bank["xi"]
        A0 = base.input_field(seeds, xi[:, :N], xi[:, N].imag * math.sqrt(2.0))
        pd = base.pump_drift(idx)

        def ref(K):
            dz = model.cfg.L / K
            zm = (torch.arange(K, device=DEV) + 0.5) * dz
            g = base.gP0() * torch.exp(-base.alpha * zm)
            Hh = torch.exp(0.5j * base.Knom * dz)
            Af = A0
            for k in range(K):
                A = torch.fft.ifft(Af * Hh, norm="ortho")
                A = A * torch.exp(1j * (g[k] * dz) * pd[:, None, None] * (A.real ** 2 + A.imag ** 2))
                Af = torch.fft.fft(A, norm="ortho") * Hh
            return Af
        rel = lambda x, y: float(((x - y).abs().pow(2).sum(-1) / y.abs().pow(2).sum(-1)).sqrt().mean())
        r20 = rel(o["states"][2], ref(20))
        fine = ref(616)
        d = [rel(o["states"][r], fine) for r in range(3)]
        good = r20 < 1e-4 and d[0] < d[1] < d[2]
        ok &= good
        print(f"[3] R3 vs plain 20-step Strang: {r20:.2e}; distance to a 616-step solution R1/R2/R3: {d[0]:.3e} / {d[1]:.3e} / {d[2]:.3e} -> {'OK' if good else 'WRONG'}", flush=True)
    print("ALL OK" if ok else "FAILURES", flush=True)


if __name__ == "__main__":
    main()
