"""v12 R0 summary: residual size of each base model on the residual pool, its Monte Carlo sampling variance, and the
share of map-residual variance covered by the top 20 components of L1's map residuals.  -> results_v12/r0_summary.json"""
import os, sys, json, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_lib as L
import v5_common as C

out = {}
for b in [x for x in ("L1", "S3", "LLT", "BR") if os.path.exists(os.path.join(L.CA, f"pred_{x}.npz"))]:
    D = L.Data(b)
    rec = dict(spec_rms=float(np.sqrt((D.Ys ** 2).mean())), map_rms=float(np.sqrt((D.Rm.astype(np.float64) ** 2).mean())),
               spec_bias_rms=float(np.sqrt((D.Ys.mean(0) ** 2).mean())), map_bias_rms=float(np.sqrt((D.Rm.astype(np.float64).mean(0) ** 2).mean())),
               spec_cover_10=D.spec_cover, map_cover_20_L1basis=D.map_cover)
    if D.mc is not None:
        vs = ((D.mc["spec_a"] - D.mc["spec_b"]) ** 2).mean() / 2; vm = ((D.mc["map_a"] - D.mc["map_b"]).astype(np.float64) ** 2).mean() / 2
        rec.update(mc_spec_rms=float(math.sqrt(vs)), mc_map_rms=float(math.sqrt(vm)), mc_spec_share=float(vs / (D.Ys ** 2).mean()), mc_map_share=float(vm / (D.Rm.astype(np.float64) ** 2).mean()))
    out[b] = rec
    print(b, {k: round(v, 4) for k, v in rec.items()}, flush=True)
    del D
C.jdump(out, os.path.join(L.V12, "r0_summary.json"))
