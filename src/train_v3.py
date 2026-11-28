"""v3 training: deterministic statistics propagation (LNA / sigma points) on the v2 ABC model.

    python src/train_v3.py --name LNA --mode lna --minutes 45 --B 4
    python src/train_v3.py --name SIGMA --mode sigma --k-star 11 --minutes 50 --B 8
    python src/train_v3.py --name MC65 --mode mc --shots 65 --minutes 45 --B 8     (matched control)

Same loss as v2 (RMSE spectrum + RMSE map + small penalties), DEL penalty (lambda 0.1, MI band)
with the Hamiltonian's gamma*P0 FIXED at the reference value, and a prior keeping the learned
gamma*P0 near it.  Wall-clock budget; checkpoint every 10 min and at every improvement;
re-running the same command resumes.  Val only: the test split is never read here.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset
from train import LR, CLIP, DEV, atomic_save, draw_xi, rmse, evaluate, Logger
import statprop as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results_v2"); V3 = os.path.join(ROOT, "results_v3")
CK = os.path.join(V3, "checkpoints")
GP0_REF = json.load(open(os.path.join(V2, "A_fix", "learned_params.json")))["gP0"]
GP0_PRIOR_SIGMA = 0.05


def build(mode, k_star, n_bins, init="ABC_s0"):
    ds = Dataset()
    cfgd = json.load(open(os.path.join(V2, init, "config.json")))
    m = MIModel(PhysConfig(**cfgd["cfg"]), ds.wl, "ABC", DEV)
    m.load_state_dict(torch.load(os.path.join(V2, "checkpoints", f"{init}_best.pt"), map_location=DEV,
                                 weights_only=False)["model"])
    sm = None if mode == "mc" else sp.StatModel(m, GP0_REF, mode=mode, k_star=k_star, n_bins=n_bins or m.nb)
    return ds, m, sm, cfgd


def make_opt(m, sm):
    groups = []
    for n, p in m.named_parameters():
        if not p.requires_grad:
            continue
        key = n.split(".")[0]
        lr = LR["branch"] if key == "branches" else LR[key]
        groups.append(dict(params=[p], lr=lr, base_lr=lr, name=n))
    if sm is not None and sm.extra is not None:
        groups.append(dict(params=[sm.extra], lr=0.02, base_lr=0.02, name="tech_log_sigma"))
    return torch.optim.Adam(groups, betas=(0.9, 0.99))


@torch.no_grad()
def eval_det(sm, split, B=10, keep=False):
    specs, maps = [], []
    for i in range(0, split["seeds"].shape[0], B):
        o = sm(split["seeds"][i:i + B], split["idx"][i:i + B], ckpt=False)
        specs.append(o["spec"]); maps.append(o["map"])
    s, mp = torch.cat(specs), torch.cat(maps)
    r = dict(spec_rmse=rmse(s, split["spec"]).item(), map_rmse=rmse(mp, split["map"]).item())
    if keep:
        r["pred_spec"], r["pred_map"] = s.cpu().numpy(), mp.cpu().numpy()
    return r


@torch.no_grad()
def refit_scale(m, sm, tr, n=64):
    """Closed-form global spectral scale + background for the deterministic forward."""
    m.bg.zero_()
    o = [sm(tr["seeds"][i:i + 8], tr["idx"][i:i + 8], ckpt=False)["spec"] for i in range(0, n, 8)]
    X = torch.cat(o).reshape(-1).double(); Y = tr["spec"][:n].reshape(-1).double()
    A = torch.stack([X, torch.ones_like(X)], 1)
    a, b = [float(v) for v in torch.linalg.lstsq(A, Y[:, None]).solution.ravel()]
    if a <= 0:
        a, b = float((X * Y).sum() / (X * X).sum()), 0.0
    m.log_scale += math.log(a); m.bg.fill_(b)
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--mode", required=True)
    ap.add_argument("--minutes", type=float, default=45); ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--k-star", type=int, default=11); ap.add_argument("--n-bins", type=int, default=0)
    ap.add_argument("--shots", type=int, default=65); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--del-lambda", type=float, default=0.1); ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--train-n", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(V3, a.name); os.makedirs(out, exist_ok=True); os.makedirs(CK, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already finished"); return
    log = Logger(os.path.join(out, "log.txt"))
    torch.manual_seed(a.seed)
    ds, m, sm, cfgd = build(a.mode, a.k_star, a.n_bins)
    tr = ds.torch_split(ds.big_train(a.train_n) if a.train_n else "train", DEV)
    va = ds.torch_split("val", DEV)
    opt = make_opt(m, sm)
    gen = torch.Generator().manual_seed(a.seed + 100)
    state = dict(step=0, elapsed=0.0, hist=[], gn=[], best=float("inf"), best_step=-1, last_ck=0.0, skipped=0)
    ck_path, best_path = os.path.join(CK, f"{a.name}.pt"), os.path.join(CK, f"{a.name}_best.pt")

    def save(path):
        atomic_save(dict(model=m.state_dict(), extra=None if sm is None or sm.extra is None else sm.extra.detach().cpu(),
                         opt=opt.state_dict(), state=state, gen=gen.get_state()), path)

    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; gen.set_state(ck["gen"].cpu())
        if ck["extra"] is not None:
            with torch.no_grad():
                sm.extra.copy_(ck["extra"].to(DEV))
        log(f"[{a.name}] RESUMED at step {state['step']} ({state['elapsed']/60:.1f} min)")
    else:
        if a.refit and sm is not None:
            sc = refit_scale(m, sm, tr)
            log(f"[{a.name}] refit global scale x{sc[0]:.3g}, background {sc[1]:.3g}")
        log(f"[{a.name}] mode={a.mode} minutes={a.minutes} B={a.B} k*={a.k_star} bins={None if sm is None else sm.basis.bins.numel()} "
            f"shots={a.shots if a.mode == 'mc' else None} train_cases={tr['seeds'].shape[0]} del_lambda={a.del_lambda} gP0_ref={GP0_REF:.2f} seed={a.seed} init=ABC_s0_best")
        json.dump(dict(vars(a), gP0_ref=GP0_REF, gP0_prior_sigma=GP0_PRIOR_SIGMA, cfg=cfgd["cfg"], init="results_v2 ABC_s0_best"),
                  open(os.path.join(out, "config.json"), "w"), indent=1)

    def do_eval():
        if a.mode == "mc":
            return evaluate(m, va, n_shots=512)
        return eval_det(sm, va)

    if not state["hist"]:
        ev = do_eval()
        state["hist"].append(dict(step=0, t_min=0.0, val_spec=ev["spec_rmse"], val_map=ev["map_rmse"], gP0=float(m.gP0())))
        log(f"[{a.name}] step 0 | VAL spec {ev['spec_rmse']:.4f} map {ev['map_rmse']:.4f} | gP0 {float(m.gP0()):.2f}")
    budget = a.minutes * 60
    t0 = time.time() - state["elapsed"]
    n_tr = tr["seeds"].shape[0]
    xi = None; run = dict(s=0.0, mp=0.0, d=0.0, n=0)
    all_params = [p for g in opt.param_groups for p in g["params"]]
    while True:
        el = time.time() - t0; state["elapsed"] = el
        if el >= budget:
            break
        frac = el / budget
        mult = 1.0 if frac < 0.7 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.7) / 0.3))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        bi = torch.randint(0, n_tr, (a.B,), generator=gen).to(DEV)
        if a.mode == "mc":
            if xi is None or state["step"] % 200 == 0:
                xi = draw_xi(a.shots, m.cfg.N, gen)
            o = m(tr["seeds"][bi], tr["idx"][bi], xi, n_traj=16 if a.del_lambda > 0 else 0)
            if a.del_lambda > 0:
                o["del"] = sp.del_fixed_ref(m, o["U"], 0, o["pd"], GP0_REF)
        else:
            o = sm(tr["seeds"][bi], tr["idx"][bi], want_del=a.del_lambda > 0)
        ls, lm = rmse(o["spec"], tr["spec"][bi]), rmse(o["map"], tr["map"][bi])
        loss = ls + lm + sum(m.correction_penalty().values())
        loss = loss + 1e-6 * sum((p ** 2).sum() for p in m.branches.parameters())
        loss = loss + 1e-2 * ((m.log_gP0 - math.log(GP0_REF)) / GP0_PRIOR_SIGMA) ** 2
        if a.del_lambda > 0:
            loss = loss + a.del_lambda * o["del"]
        opt.zero_grad(set_to_none=True)
        ok = bool(torch.isfinite(loss))
        sq = 0.0
        if ok:
            loss.backward()
            for p in all_params:
                if p.grad is None:
                    continue
                n_ = p.grad.norm()
                if not torch.isfinite(n_):
                    ok = False; break
                sq += float(n_) ** 2
                if n_ > CLIP:
                    p.grad.mul_(CLIP / n_)
        if ok:
            opt.step()
            run["s"] += ls.item(); run["mp"] += lm.item(); run["d"] += float(o["del"]) if a.del_lambda > 0 else 0.0; run["n"] += 1
        else:
            opt.zero_grad(set_to_none=True); state["skipped"] += 1
        state["gn"].append([state["step"], math.sqrt(sq) if ok else float("nan"), float(ls) if ok else float("nan"),
                            float(lm) if ok else float("nan")])
        state["step"] += 1
        el = time.time() - t0
        if state["step"] % a.eval_every == 0 or el >= budget:
            ev = do_eval(); tot = ev["spec_rmse"] + ev["map_rmse"]
            n = max(run["n"], 1)
            rec = dict(step=state["step"], t_min=el / 60, train_spec=run["s"] / n, train_map=run["mp"] / n, train_del=run["d"] / n,
                       val_spec=ev["spec_rmse"], val_map=ev["map_rmse"], gP0=float(m.gP0()), noise_db=float(m.noise_db),
                       seed_db=float(m.seed_db), pjit=float(m.pjit()), grad_norm=math.sqrt(sq), skipped=state["skipped"])
            if sm is not None and sm.extra is not None:
                rec["tech_sigma"] = torch.exp(sm.extra).tolist()
            state["hist"].append(rec); run = dict(s=0.0, mp=0.0, d=0.0, n=0)
            if math.isfinite(tot) and tot < state["best"]:
                state["best"], state["best_step"] = tot, state["step"]; save(best_path)
            log(f"[{a.name}] step {state['step']} t={el/60:.1f}m | train spec {rec['train_spec']:.4f} map {rec['train_map']:.4f} "
                f"del {rec['train_del']:.2e} | VAL spec {ev['spec_rmse']:.4f} map {ev['map_rmse']:.4f} | gP0 {rec['gP0']:.2f} "
                f"noise {rec['noise_db']:.1f}dB seed {rec['seed_db']:.1f}dB pjit {rec['pjit']:.3f} |g| {math.sqrt(sq):.2e} skipped {state['skipped']}"
                + (f" tech {['%.3g' % v for v in rec['tech_sigma']]}" if "tech_sigma" in rec else ""))
            json.dump(state["hist"], open(os.path.join(out, "history.json"), "w"), indent=1)
            np.save(os.path.join(out, "gradnorms.npy"), np.asarray(state["gn"], dtype=np.float64))
        if el - state["last_ck"] >= 600:
            state["last_ck"] = el; save(ck_path)
    save(ck_path)
    # ---------------- final (val only) ----------------
    if os.path.exists(best_path):
        ck = torch.load(best_path, map_location=DEV, weights_only=False)
        m.load_state_dict(ck["model"])
        if ck["extra"] is not None:
            with torch.no_grad():
                sm.extra.copy_(ck["extra"].to(DEV))
    fin = dict(name=a.name, mode=a.mode, steps=state["step"], best_step=state["best_step"], minutes=state["elapsed"] / 60,
               seed=a.seed, skipped_steps=state["skipped"], train_cases=int(tr["seeds"].shape[0]))
    if a.mode == "mc":
        for n in (65, 2048):
            ev = evaluate(m, va, n_shots=n, seed=2024, B=4, keep=(n == 2048))
            fin[f"val_spec_rmse_{n}"], fin[f"val_map_rmse_{n}"] = ev["spec_rmse"], ev["map_rmse"]
        fin["val_spec_rmse"], fin["val_map_rmse"] = fin["val_spec_rmse_2048"], fin["val_map_rmse_2048"]
    else:
        ev = eval_det(sm, va, keep=True)
        fin["val_spec_rmse"], fin["val_map_rmse"] = ev["spec_rmse"], ev["map_rmse"]
        with torch.no_grad():
            o = sm(va["seeds"][:8], va["idx"][:8], ckpt=False)
        fin["lna_log_growth"] = float(o["growth"]) if "growth" in o else None
        fin["top_r_var_frac"] = float(o["frac"]) if "frac" in o else None
        if sm.extra is not None:
            fin["tech_sigma"] = dict(zip(sp.TECH_NAMES, torch.exp(sm.extra).tolist()))
        # the same parameters evaluated with ordinary Monte Carlo shots, for reference
        mc = evaluate(m, va, n_shots=2048, seed=2024, B=4)
        fin["val_spec_rmse_mc2048"], fin["val_map_rmse_mc2048"] = mc["spec_rmse"], mc["map_rmse"]
    np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=ev["pred_spec"], val_map=ev["pred_map"])
    g = np.asarray(state["gn"], dtype=np.float64)[:, 1]; gf = g[np.isfinite(g)]
    fin["grad"] = dict(median=float(np.median(gf)), p99=float(np.percentile(gf, 99)), max=float(gf.max()),
                       frac_gt_1e3=float((gf > 1e3).mean()), nonfinite_steps=int((~np.isfinite(g)).sum()))
    from lyapunov import ftle
    lg = ftle(m, va)
    fin["chaos_log_growth"] = float(lg[-1])
    fin["learned"] = {k: v for k, v in m.summary().items() if isinstance(v, float)}
    json.dump(fin, open(os.path.join(out, "final.json"), "w"), indent=1)
    np.save(os.path.join(out, "gradnorms.npy"), np.asarray(state["gn"], dtype=np.float64))
    log(f"[{a.name}] FINAL best step {state['best_step']}/{state['step']}: VAL spec {fin['val_spec_rmse']:.4f} map {fin['val_map_rmse']:.4f} "
        f"| grad median {fin['grad']['median']:.3g} >1e3 {100*fin['grad']['frac_gt_1e3']:.1f}% | chaos {fin['chaos_log_growth']:.2f}")


if __name__ == "__main__":
    main()
