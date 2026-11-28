"""v5: consistency residual between routes for the UNTRAINED three-route network (nominal physics,
v2 starting noise), on the non-band val cases, 512 shots.  Reference curve for consistency_vs_z.png.
Also the untrained per-route DEL residual and chaos score.  Writes results_v5/nominal_consistency.json."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import train_v5 as T
from v5_common import V5

D = C.V5Data()
va = D.torch("val_nb")
torch.manual_seed(0)
model = T.build("b1", D)
p = T.predict(model, va["seeds"], va["idx"], 512, 999, B=7, per_route=True)
mean = D.train_mean("train")
tspec, tmap = va["spec"].cpu().numpy(), va["map"].cpu().numpy()
out = dict(z_m=[(s + 1) * model.cfg.L / T.N_SYNC * 1000 for s in range(T.N_SYNC)], cons=p["cons"].tolist(),
           val_nb=C.summarize(C.per_case(p["spec"], p["map"], tspec, tmap, mean["spec"], mean["map"])),
           val_nb_routes=[C.summarize(C.per_case(sp, mp, tspec, tmap, mean["spec"], mean["map"])) for sp, mp in p["routes"]],
           chaos=T.chaos(model, va), del_profile=T.del_profiles(model, va),
           note="untrained: nominal physics, v2 starting noise, no spectral scale fit")
C.jdump(out, os.path.join(V5, "nominal_consistency.json"))
print("nominal consistency mean over z:", np.asarray(p["cons"]).mean(0), "chaos", out["chaos"])
