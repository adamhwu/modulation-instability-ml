"""v8 step 3 (widened): no-training scan of the physical assumptions of the frozen BASE, scored by the
MATCH OF THE PATTERN (correlation of map - train mean with the measurement, off-diagonal, 70 val
cases, 512 shots), not by map error.  One factor at a time around a reference with the input noise
10 dB below the calibrated level (so that the structure is visible), plus noise-source mixes.
Resumable (results_v8/scan.json).
"""
import os, sys, json, math, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
import v8_common as C8
from v8_common import V8, DEV

REF = dict(noise=-10.0)


def settings():
    S = []
    add = lambda fac, **kw: S.append((fac, dict(REF, **kw)))
    for nd in (0.0, -5.0, -10.0, -15.0, -20.0):
        add("noise level", noise=nd)
    for p in np.round(np.arange(-0.20, 0.2001, 0.02), 2):
        add("pump power", pump=float(p))
    for b in np.round(np.arange(-0.20, 0.2001, 0.02), 2):
        add("beta2 scale", beta2=float(b))
    for b in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0):
        add("beta3 scale", beta3=float(b))
    for s in (-6.0, -3.0, 3.0, 6.0):
        add("seed power", seed=float(s))
    for d in (0.25, 0.5, 0.75, 1.5, 2.0, 4.0):
        add("seed duration", dur=float(d))
    for d in (0.25, 0.5, 0.75, 1.5, 2.0):
        add("pump duration", pdur=float(d))
    for t in (-1.0, -0.5, -0.25, -0.1, -0.05, 0.05, 0.1, 0.25, 0.5, 1.0):
        add("seed delay (envelope + carrier)", tau=float(t))
    for t in (-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0):
        add("seed phase linear in frequency", ph_lin=float(t))
    for q in (-0.5, -0.2, -0.1, 0.1, 0.2, 0.5):
        add("seed phase quadratic in frequency", ph_quad=float(q))
    for o in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0):
        add("seed-pump phase offset", phi_off=float(o))
    add("phase sign", phi_sign=-1.0)
    for c in (-1.0, -0.5, 0.5, 1.0):
        add("seed chirp", chirp=float(c))
    for f in (0.5, 0.75, 1.5, 2.0):
        add("detector resolution", det_fwhm=float(f))
    for f in (0.0, 4.0):
        add("detector noise", det_noise=float(f))
    add("noise shape", white=1.0)
    for dl in (-0.4, -0.2, 0.2, 0.4):
        add("pump wavelength", dlam_pump=float(dl))
    for dl in (-0.3, -0.15, 0.15, 0.3):
        add("seed wavelength", dlam_seed=float(dl))
    for nd in (-10.0, -20.0):                                   # noise-source mixes (per-shot line noise)
        for pa in (0.0, 0.03, 0.10):
            for sa in (0.0, 0.10, 0.30):
                for sp in (0.0, 0.3, 1.0):
                    if pa == sa == sp == 0.0:
                        continue
                    S.append(("noise-source mix", dict(noise=nd, pump_amp=pa, seed_amp=sa, seed_phase=sp)))
        for pp in (0.3, 1.0):
            S.append(("noise-source mix", dict(noise=nd, pump_phase=pp)))
    return S


def main():
    t0 = time.time()
    D = C.V5Data()
    va = D.torch("val_nb"); vmap = va["map"].cpu().numpy(); vspec = va["spec"].cpu().numpy()
    mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64)
    model = C7.build_v7(D, cond=dict(C7.NOMINAL), line=True, latent=True); model.eval()
    b = model.base
    Om = b.Om.double()
    K0 = b.Knom.clone(); nshape0 = b.noise_shape.detach().clone()
    fw0 = b.log_det_fwhm.detach().clone(); dn0 = b.log_det_noise.detach().clone()
    pf0, sf0 = b.cfg.pump_fwhm, b.cfg.seed_fwhm
    cond0 = dict(model.icond)
    zero = torch.zeros(2, device=DEV)
    path = os.path.join(V8, "scan.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    S = settings()
    print(len(S), "settings", flush=True)
    for fac, s in S:
        key = fac + "|" + json.dumps(s, sort_keys=True)
        if key in res:
            continue
        with torch.no_grad():
            b.Knom.copy_(K0 + (s.get("beta2", 0.0) * b.cfg.beta2 / 2 * Om ** 2 + s.get("beta3", 0.0) * b.cfg.beta3 / 6 * Om ** 3).to(K0.dtype))
            b.noise_shape.copy_(nshape0 * (0.0 if s.get("white") else 1.0))
            b.log_det_fwhm.copy_(fw0 + math.log(s.get("det_fwhm", 1.0)))
            b.log_det_noise.copy_(dn0 + (math.log(s.get("det_noise", 1.0)) if s.get("det_noise", 1.0) > 0 else -30.0))
        b.cfg.pump_fwhm = pf0 * s.get("pdur", 1.0)
        model.icond = dict(cond0, **{k: s[k] for k in ("tau", "dur", "chirp", "phi_off", "phi_sign", "ph_lin", "ph_quad", "dlam_pump", "dlam_seed") if k in s})
        sa = torch.tensor([s.get("pump_amp", 0.0), s.get("seed_amp", 0.0)], device=DEV); sp = torch.tensor([s.get("pump_phase", 0.0), s.get("seed_phase", 0.0)], device=DEV)
        model.line_sigmas = lambda sa=sa, sp=sp: (sa, sp)
        z = torch.zeros(va["seeds"].shape[0], 4, device=DEV); z[:, 0] = s.get("pump", 0.0); z[:, 1] = s.get("seed", 0.0); z[:, 2] = s["noise"]
        try:
            ps, pm = C7.predict(model, va["seeds"], va["idx"], 512, 2024, z=z)
            d = C8.decomp(pm, vmap, mu)
            rec = dict(factor=fac, setting=s, size=d["size"], corr=d["corr"], offdiag_skill=d["offdiag_skill"], spec_rmse=float(np.sqrt(((ps - vspec) ** 2).mean())),
                       map_rmse=float(np.sqrt(((pm - vmap) ** 2).mean())), finite=bool(np.isfinite(pm).all()))
        except Exception as e:
            rec = dict(factor=fac, setting=s, error=repr(e))
        res[key] = rec
        C.jdump(res, path)
        show = {k: v for k, v in s.items() if not (k == "noise" and v == REF["noise"] and len(s) > 1)}
        print(f"{fac:34s} {json.dumps(show):62s} " + (f"corr {rec['corr']:+.3f} size {rec['size']:.2f} spec {rec['spec_rmse']:.4f} map {rec['map_rmse']:.4f}" if "corr" in rec else rec["error"][:80])
              + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"scan done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
