"""v15 S0 sanity check: reproduce v14's P3k numbers for two v14 models with the v15 metric code and split access.
Models: BRc (clean bridge, tasks 1-2) and the E2_T4_real 4-head ensemble (task 4).  This re-reads P3k labels for two
ALREADY-SCORED models only; no new model sees P3k here.  Logged in NOTES_v15.md.

    python src/v15_sanity.py        (GPU queue job)
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["MI_TEST_UNLOCK"] = "1"
import v13_common as V
import v14_common as W
import v14_bridge as BR14
import v14_tasks as TK14
import v15_common as U

E = U.Exp(2)
lab = E.labels("P3k")
F14 = json.load(open(os.path.join(W.V14, "final", "final.json"), encoding="utf-8"))["results"]
ps, pm = BR14.predict("P3k")
out = dict(BRc_T1=dict(v15=U.c1_spec(E, ps, lab["spec"]), v14=F14["E2|T1|BRc|P3k"]["C1"]),
           BRc_T2=dict(v15=U.c1_map(E, pm, lab["map"]), v14=F14["E2|T2|BRc|P3k"]["C1"]))
E14 = TK14.Exp(2)
y = np.mean([TK14.predict(f"E2_T4_real_h{h}", E14, lab) for h in range(4)], 0)
k = [k for k in F14 if k.startswith("E2|T4|E2_T4_real_ens") and k.endswith("|P3k")][0]
out["E2_T4_real_ens4"] = dict(v15=U.c1_spec(E, y, lab["spec"]), v14=F14[k]["C1"])
for k, v in out.items():
    v["match"] = bool(abs(v["v15"] - v["v14"]) < 5e-3)
U.jdump(out, os.path.join(U.V15, "sanity_s0.json"))
print(json.dumps(out, indent=1))
os.environ.pop("MI_TEST_UNLOCK")
