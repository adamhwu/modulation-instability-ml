"""v10 follow-up (no training): do the three pooled same-resolution routes of D_ens differ in entropy / predictability?
Per route, on the 70 non-band val cases (1,024 shots, the same noise draw for all three routes):
  pool weight; accuracy of the route alone; spectral entropy and shot-to-shot fluctuation of the field along the fibre;
  Gaussian entropy of the detected shot distribution, 0.5 log det(cov) per case (82 pixels); branch output size;
  how different the routes' mean spectra are (the between-route term the pool adds)."""
import os, sys, json, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v9_common as C9, v10_s0 as S0, train_v5 as T
import v10_final as VF
from v5_common import DEV

D = C.V5Data(); va = D.torch("val_nb"); van = {k: v.cpu().numpy() for k, v in va.items()}; mean = D.train_mean("train")
model, fin = VF.load_v10("D_ens", D)
base = model.base; band = base.band_idx
groups, edges = S0.band_groups(base)
w = torch.softmax(model.ens_logits, 0).detach().cpu().numpy()
bank = model.draw_bank(1024, torch.Generator().manual_seed(2024))
R = model.groutes
K = R[0].K
ent = np.zeros((3, K + 1)); fluc = np.zeros((3, K + 1)); H = [[], [], []]; brms = np.zeros(3); nb_ = 0
ps_r, pm_r = [[], [], []], [[], [], []]; dmean = []
with torch.no_grad():
    for i in range(0, 70, 5):
        sd, ix = va["seeds"][i:i + 5], va["idx"][i:i + 5]
        model._line, model._z, model._lat = None, None, None
        xi = bank["xi"]; pd = base.pump_drift(ix)
        A0 = base.input_field(sd, xi[:, :model.cfg.N], xi[:, model.cfg.N].imag * math.sqrt(2.0))
        ops = [r.ops(model, pd) for r in R]
        means = []
        for ri, r in enumerate(R):
            x = A0; st = []
            for k in range(K + 1):
                if k > 0:
                    x = r.layer(model, x, k - 1, ops[ri], st)
                p = S0.bandpow(x, band, groups)
                pm_ = p.mean(1); q = pm_ / pm_.sum(-1, keepdim=True)
                ent[ri, k] += float((-(q * torch.log(q + 1e-30)).sum(-1)).mean())
                fluc[ri, k] += float((p.std(1) / p.mean(1).clamp_min(1e-30)).mean())
            brms[ri] += float(np.mean([math.sqrt(float(v)) for _, v in st])) if st else 0.0
            Sd = model._detect(x, ix, xi)                                   # (B, S, 82) detected shots
            m_, r_ = T.shot_stats(Sd)
            ps_r[ri].append((m_ + base.bg).float().cpu().numpy()); pm_r[ri].append(r_.float().cpu().numpy())
            Xc = Sd - Sd.mean(1, keepdim=True)
            cov = Xc.transpose(1, 2) @ Xc / (Sd.shape[1] - 1)
            ld = torch.linalg.slogdet(cov.double() + 1e-12 * torch.eye(82, device=DEV, dtype=torch.float64))[1]
            H[ri] += (0.5 * ld).cpu().numpy().tolist()
            means.append(m_)
        d = [float(((means[a] - means[b]) ** 2).mean().sqrt() / means[0].abs().mean()) for a, b in ((0, 1), (0, 2), (1, 2))]
        dmean.append(d); nb_ += 1
ent /= nb_; fluc /= nb_; brms /= nb_
out = dict(pool_weights=w.tolist(), routes={})
zb = np.array(R[0].zb) * 1000
for ri, src in enumerate(("R1", "R2", "R3")):
    ps, pm = np.concatenate(ps_r[ri]), np.concatenate(pm_r[ri])
    m, _ = C9.metrics(ps, pm, van, mean)
    out["routes"][f"route {ri} (from J_s0 {src})"] = dict(pool_weight=float(w[ri]), val_spec=m["spec_rmse"], val_map=m["map_rmse"], map_skill=m["map_skill"],
        output_entropy_mean=float(np.mean(H[ri])), entropy_end=float(ent[ri, -1]), entropy_135m=float(np.interp(134.75, zb, ent[ri])), fluct_end=float(fluc[ri, -1]),
        fluct_peak=float(fluc[ri].max()), fluct_peak_z_m=float(zb[int(fluc[ri].argmax())]), branch_rms=float(brms[ri]))
H = np.array(H)
out["output_entropy_diff_vs_route1_per_case"] = {f"route {r} - route 1": dict(mean=float((H[r] - H[1]).mean()), sd=float((H[r] - H[1]).std()), frac_positive=float(((H[r] - H[1]) > 0).mean())) for r in (0, 2)}
out["mean_spectrum_difference_rel"] = dict(zip(("0-1", "0-2", "1-2"), np.mean(dmean, 0).round(4).tolist()))
C.jdump(out, os.path.join(C.ROOT, "results_v10", "ens_entropy.json"))
print(json.dumps(out, indent=1))
