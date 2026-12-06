"""v14 clean bridge: the v9 16-head bridge (sum_seeds; 8 heads on W_s0, 8 on L1_s0) retrained on CLEAN physics
(drift held at the training average, v14_common.clean_physics) with the v9 recipe unchanged (AdamW 1e-3, wd 1e-5,
batch 64, cosine over 30,000 steps, val every 250 steps on the 70 non-band val cases, stop 6,000 after the best).
Seed input: (lam1, lam2) standardised + cos, sin of each ABSOLUTE phase, both seed orders averaged (seed-exchange
symmetric, so the model is a function of the ranked seeds).  No case index anywhere.

    python src/v14_bridge.py train           (GPU queue job)
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_bridge as B6
import v9_bridge as B9
import v13_common as V
import v14_common as W
from v4_p1 import mean_init, rmse
from v5_common import DEV

BD = os.path.join(W.V14, "bridge"); os.makedirs(BD, exist_ok=True)
RUNS = ("W_s0", "L1_s0"); NH = 8


def phys_set(run, split, seeds=None):
    c = W.load_phys(run, split)
    s = dict(seeds=torch.tensor(c["seeds"] if seeds is None else seeds, dtype=torch.float32, device=DEV),
             sphys=torch.tensor(c["spec"], dtype=torch.float32, device=DEV), mphys=torch.tensor(c["map"].astype(np.float32), device=DEV), idx=c["idx"])
    s["pf"] = B6.phys_feats(s["sphys"], s["mphys"])
    return s


def name(run, h):
    return f"BRc__{run}__h{h}"


def train():
    D = V.get_data()
    for run in RUNS:
        tr, va = phys_set(run, "train"), phys_set(run, "val_nb")
        assert np.array_equal(tr["idx"], D.idx["train"]) and np.array_equal(va["idx"], D.idx["val_nb"])
        Ltr, Lva = V.labels(D, D.idx["train"]), V.labels(D, D.idx["val_nb"])
        for s, L in ((tr, Ltr), (va, Lva)):
            s["spec"] = torch.tensor(L["spec"], dtype=torch.float32, device=DEV); s["map"] = torch.tensor(L["map"], device=DEV)
        L0, _ = mean_init(tr, 82)
        for h in range(NH):
            nm = name(run, h)
            if os.path.exists(os.path.join(BD, nm + ".json")):
                print(nm, "done"); continue
            torch.manual_seed(h); t0 = time.time()
            inp = B6.Inputs("seeds", tr["seeds"], tr["pf"])
            net = B9.BridgeD(inp.d, L0, "sum", False).to(DEV)
            Xtr, Xva = inp(tr["seeds"], tr["pf"]), inp(va["seeds"], va["pf"])
            g = torch.Generator(device=DEV).manual_seed(h + 1)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30000)
            best, best_state, best_step = 1e9, None, 0
            for step in range(30001):
                if step % 250 == 0:
                    net.eval()
                    with torch.no_grad():
                        o = net(Xva, va["sphys"], va["mphys"])
                        v = rmse(o["spec"], va["spec"]).item() + rmse(o["map"], va["map"]).item()
                    net.train()
                    if v < best:
                        best, best_step = v, step; best_state = {k: t.clone() for k, t in net.state_dict().items()}
                    if step - best_step >= 6000 or step == 30000:
                        break
                b = torch.randint(0, Xtr.shape[0], (64,), generator=g, device=DEV)
                o = net(Xtr[b], tr["sphys"][b], tr["mphys"][b])
                loss = rmse(o["spec"], tr["spec"][b]) + rmse(o["map"], tr["map"][b])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            torch.save(dict(state=best_state, run=run, mu=inp.mu.cpu(), sd=inp.sd.cpu(), pm=inp.pm.cpu(), ps=inp.ps.cpu(), L0=L0.cpu()), os.path.join(BD, nm + ".pt"))
            W.jdump(dict(name=nm, run=run, h=h, best_step=best_step, val_sum_rmse=best, minutes=(time.time() - t0) / 60), os.path.join(BD, nm + ".json"))
            print(f"[{nm}] val spec+map rmse {best:.4f} at step {best_step} | {(time.time() - t0) / 60:.1f} min", flush=True)
            del net, opt; torch.cuda.empty_cache()


@torch.no_grad()
def predict(split, runs=RUNS, nh=NH, seeds=None):
    """Average of the clean bridge heads on a split whose clean physics is cached -> numpy spec (n,82), map (n,82,82)."""
    S, M, k = 0.0, 0.0, 0
    for run in runs:
        s = phys_set(run, split, seeds)
        for h in range(nh):
            ck = torch.load(os.path.join(BD, name(run, h) + ".pt"), map_location=DEV, weights_only=False)
            inp = B6.Inputs.__new__(B6.Inputs)
            inp.kind, inp.mu, inp.sd, inp.pm, inp.ps, inp.pv, inp.pz_sd = "seeds", ck["mu"].to(DEV), ck["sd"].to(DEV), ck["pm"].to(DEV), ck["ps"].to(DEV), None, None
            net = B9.BridgeD(B6.D_IN["seeds"], ck["L0"].to(DEV), "sum", False).to(DEV); net.load_state_dict(ck["state"]); net.eval()
            X = inp(s["seeds"], s["pf"]); os_, om_ = [], []
            for a in range(0, X.shape[0], 512):
                o = net(X[a:a + 512], s["sphys"][a:a + 512], s["mphys"][a:a + 512])
                os_.append(o["spec"]); om_.append(o["map"])
            S = S + torch.cat(os_); M = M + torch.cat(om_); k += 1
            del net
        del s; torch.cuda.empty_cache()
    return (S / k).cpu().numpy(), (M / k).cpu().numpy()


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
