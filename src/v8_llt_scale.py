"""v8 diagnostic (outside the 2,989-case protocol, val only): how far does a seeds-only network get with
more training cases, and does the jitter term start to pay once the spectrum is predicted well?
Training cases are drawn from the usable pool (non-band, not test, not band set, not val).
Modes: plain LL^T and LL^T + jitter term from its own predicted spectrum (t initialised at 2)."""
import os, sys, json, time, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
import v8_llt_jit as LJ
from v8_common import V8, DEV
from v4_p1 import mean_init, rmse

def main():
    D = C.V5Data(); tr0, va = D.torch("train"), D.torch("val_nb")
    mean = D.train_mean("train"); mu_map = np.asarray(mean["map"], dtype=np.float64); ms = np.asarray(mean["spec"], dtype=np.float64)
    rows = C8.usable_pool(D); pidx = np.asarray(D.pool["idx"])
    rows = rows[~np.isin(pidx[rows], va["idx"].cpu().numpy())]
    rng = np.random.default_rng(5); rows = rng.permutation(rows)
    mu = tr0["seeds"][:, :2].mean().repeat(2); sd = tr0["seeds"][:, :2].std().repeat(2)
    L0, s0 = mean_init(tr0, 82)
    Xva = LJ.make_x(va["seeds"], va["idx"], mu, sd)
    vspec = va["spec"].cpu().numpy().astype(np.float64)
    path = os.path.join(V8, "llt_scale.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for n in (3000, 10000, 40000):
        sel = np.sort(rows[:n])
        seeds = torch.as_tensor(np.asarray(D.pool["seeds"])[sel], dtype=torch.float32, device=DEV); idx = torch.as_tensor(pidx[sel], dtype=torch.float32, device=DEV)
        spec = torch.as_tensor(np.asarray(D.pool["spec"][sel]), dtype=torch.float32, device=DEV)
        mp = torch.as_tensor((np.asarray(D.pool["r"][sel], dtype=np.float32) + 1) / 2, device=DEV)
        Xtr = LJ.make_x(seeds, idx, mu, sd)
        steps = 6000 if n <= 3000 else 20000
        for mode in ("plain", "own_t2"):
            name = f"{mode}_n{n}"
            if name in res:
                continue
            torch.manual_seed(0)
            net = LJ.Sym(LJ.LLTJ(6, 82, L0, s0, mode), False).to(DEV)
            g = torch.Generator(device=DEV).manual_seed(1)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            best, bs_, bstep, t0 = 1e9, None, 0, time.time()
            for step in range(steps + 1):
                if step % 250 == 0 or step == steps:
                    net.eval()
                    with torch.no_grad():
                        ps, pm = net(Xva)
                        v = rmse(ps, va["spec"]).item() + rmse(pm, va["map"]).item()
                    net.train()
                    if v < best:
                        best, bstep = v, step; bs_ = {k: t.clone() for k, t in net.state_dict().items()}
                if step == steps:
                    break
                b = torch.randint(0, Xtr.shape[0], (128,), generator=g, device=DEV)
                ps, pm = net(Xtr[b])
                loss = rmse(ps, spec[b]) + rmse(pm, mp[b])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            net.load_state_dict(bs_); net.eval()
            with torch.no_grad():
                ps, pm = net(Xva)
            met = C.summarize(C.per_case(ps, pm, va["spec"], va["map"], mean["spec"], mean["map"]))
            dc = C8.decomp(pm.cpu().numpy(), va["map"].cpu().numpy(), mu_map)
            S = ps.cpu().numpy().astype(np.float64)
            res[name] = dict(mode=mode, n_train=n, steps=steps, best_step=bstep, val_spec=met["spec_rmse"], val_map=met["map_rmse"], map_skill=met["map_skill"], pattern_corr=dc["corr"],
                             spec_corr=C8.pcorr(S - ms, vspec - ms), slope_corr=C8.pcorr(np.gradient(S - ms, axis=1), np.gradient(vspec - ms, axis=1)), t=float(torch.exp(net.core.lt).detach()), minutes=(time.time() - t0) / 60)
            C.jdump(res, path); r = res[name]
            print(f"[{name:18s}] VAL spec {r['val_spec']:.4f} map {r['val_map']:.4f} skill {r['map_skill']:+.3f} pattern corr {r['pattern_corr']:+.3f} | spectrum corr {r['spec_corr']:.3f} slope corr {r['slope_corr']:.3f} | best step {bstep}/{steps} t {r['t']:.2f} | {r['minutes']:.1f} min", flush=True)
            del net
        del seeds, idx, spec, mp, Xtr; torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
