"""P6 pre-check (GPU, fixed parameters = BASE): gradient norm (loss + DEL, batch 4) and map gap to 4,096-shot
Monte Carlo (10 val cases) for regrowth variants.  Writes results_v4/p6_diag.json."""
import os, sys, json, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C
from v4_common import V4, DEV
from data import Dataset
from train import rmse
from train_v4_sigma import Branching, fidelity
ds = Dataset(); tr = ds.torch_split("train", DEV); va = ds.torch_split("val", DEV)
m, _ = C.load_abc("ABC_s0", ds)
variants = {
    "control": dict(regrow=[]),
    "b_122_132_carry": dict(regrow=[122, 132]),
    "b_122_132_capped": dict(regrow=[122, 132], gain_clip=(0.1, 100.0), d_cap="resolved"),
    "b_122_132_nocarry": dict(regrow=[122, 132], carry=False),
    "c_51_103_carry": dict(regrow=[51, 103]),
    "c_51_103_capped": dict(regrow=[51, 103], gain_clip=(0.1, 100.0), d_cap="resolved"),
    "c_51_103_nocarry": dict(regrow=[51, 103], carry=False),
    "c_51_103_r32_capped": dict(regrow=[51, 103], r_sched=(32, 32, 32), gain_clip=(0.1, 100.0), d_cap="resolved"),
}
gen = torch.Generator().manual_seed(5)
batches = [torch.randint(0, 300, (4,), generator=gen).to(DEV) for _ in range(3)]
out = {}
for name, kw in variants.items():
    br = Branching(m, **kw)
    gns = []
    for bi in batches:
        m.zero_grad(set_to_none=True)
        o = br(tr["seeds"][bi], tr["idx"][bi], want_del=True)
        loss = rmse(o["spec"], tr["spec"][bi]) + rmse(o["map"], tr["map"][bi]) + 0.1 * o["del"]
        loss.backward()
        gns.append(math.sqrt(sum(float(p.grad.norm()) ** 2 for p in m.parameters() if p.grad is not None)))
    fid = fidelity(br, m, va, n=10, shots=4096)
    out[name] = dict(grad_norms=gns, map_gap=fid["map_gap"], spec_gap=fid["spec_gap"], info=fid["info"])
    print(f"{name:24s} |g| {[f'{g:.3g}' for g in gns]}  map gap {fid['map_gap']:.4f} spec gap {fid['spec_gap']:.4f}  {fid['info'].get('regrow')}", flush=True)
    C.jdump(out, os.path.join(V4, "p6_diag.json"))
