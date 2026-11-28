"""v10 training: v9 recipe (trace shift, branch at 0.3x lr, loss = spec + 4 map + 3 slope, fixed-reference DEL,
gamma*P0 prior, sinc pulses, one-sided ASE, learned response, fine drift) on v10 routes (src/v10_model.py).

    python src/train_v10.py --name K08 --mode single --zb uniform:8 --steps 2000
    python src/train_v10.py --name RL3 --mode single --zb regional:135:3:50
    python src/train_v10.py --name S1a --mode cfr --coarse 3 --fine 5 --gates free
    python src/train_v10.py --name S1d --mode adapt --coarse 3 --adopts 1,2,4
    python src/train_v10.py --name S2_D1 --from-run S1a --detbranch
Starts from J_s0 (v8) with the routes mapped from its route R2 (--src 1), or from a finished v10 run (--from-run,
same route structure; new modules start at their initial values).  768 shots, batch 4, best state on the 70
non-band val cases (spectrum + map RMSE, 512 shots, every 100 steps), cosine decay over the last 30%.
Resumes from its checkpoint (saved every 10 minutes).  Final: val at 1,024 shots (noise seed 2024), params,
FLOPs per case, time per step, branch / filter size per metre, DEL residual, gate / resolution usage.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
import v9_common as C9
import v10_model as M
import train_v5 as T
from train_v5 import LR, LR_NEW, LAM_DEL, CLIP, atomic_save, rmse, Logger
from v5_common import DEV, ROOT

V10 = os.path.join(ROOT, "results_v10"); RUNS = os.path.join(V10, "runs"); CK = os.path.join(V10, "checkpoints")
for d_ in (RUNS, CK):
    os.makedirs(d_, exist_ok=True)
EVAL_SHOTS = 512


def parse_zb(s, L):
    kind, *a = s.split(":")
    if kind == "uniform":
        return M.uniform(L, int(a[0]))
    if kind == "regional":
        return M.regional(L, float(a[0]) / 1000.0, int(a[1]), int(a[2]))
    raise ValueError(s)


def spec_from(a, L):
    sp = dict(mode=a.mode, width_mult=a.width)
    if a.mode in ("single", "ens"):
        sp["zb"] = parse_zb(a.zb, L).tolist()
    elif a.mode == "cfr":
        sp.update(coarse=a.coarse, fine=[int(x) for x in a.fine.split(",")] if "," in a.fine else int(a.fine), gates=a.gates, gate_init=a.gate_init)
        if a.gate_init_high is not None:
            sp.update(gate_init_high=a.gate_init_high, gate_split=a.gate_split / 1000.0, gate_high_side=a.gate_high_side)
        if a.zc:
            sp["zc"] = (np.array([float(x) for x in a.zc.split(",")]) / 1000.0).tolist()
    elif a.mode == "adapt":
        sp.update(coarse=a.coarse, opts=[int(x) for x in a.adopts.split(",")])
    if a.mode == "cfr" and a.pool2:
        sp["pool2"] = True
    if a.detbranch:
        sp["detbranch"] = True
    if a.latent:
        sp["latent"] = True
    return sp


def lr_of(n, key):
    if key in ("bW1", "bb1", "bW2", "bb2"):
        return 0.3 * LR["branch"]
    if n.startswith(("db1.", "db2.", "lat_enc.")):
        return 1e-3
    if key in ("cfr_theta", "cfr_alpha", "cfr_c", "ad_c", "ad_beta", "pool2_logits", "ens_logits"):
        return 2e-2
    if key in ("line_a", "line_p", "jit_log", "jit_u"):
        return 1e-2
    if key in ("det_k", "fine_p", "fine_g"):
        return 2e-3
    if key in LR_NEW:
        return LR_NEW[key]
    if key in LR:
        return LR[key]
    raise KeyError(n)


def make_opt(model):
    groups = []
    for n, p in model.named_parameters():
        if p.requires_grad:
            lr = lr_of(n, n.split(".")[-1])
            groups.append(dict(params=[p], lr=lr, base_lr=lr, name=n))
    return torch.optim.Adam(groups, betas=(0.9, 0.99))


def val_eval(model, va, shots=EVAL_SHOTS, seed=999):
    ps, pm = C7.predict(model, va["seeds"], va["idx"], shots, seed)
    return float(np.sqrt(((ps - va["spec"].cpu().numpy()) ** 2).mean())), float(np.sqrt(((pm - va["map"].cpu().numpy()) ** 2).mean()))


def build_model(a, D):
    L = None
    if a.from_run:
        f0 = json.load(open(os.path.join(RUNS, a.from_run, "final.json"), encoding="utf-8"))
        sp = dict(f0["spec"])
        for k_ in ("detbranch", "latent", "pool2"):
            if getattr(a, k_):
                sp[k_] = True

        model = M.build(D, sp, f0["init"], f0["src"])
        st = torch.load(os.path.join(CK, f"{a.from_run}_best.pt"), map_location=DEV, weights_only=False)["model"]
        miss, unexp = model.load_state_dict(st, strict=False)
        return model, sp, f0["init"], f0["src"], list(miss)
    sp = spec_from(a, T.base_cfg().get("L", 0.385))
    if a.mode == "pool":
        model = M.build(D, sp, a.init, a.src)
        return model, sp, a.init, a.src, []
    model = M.build(D, sp, a.init, a.src)
    return model, sp, a.init, a.src, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--mode", default="single", choices=["single", "cfr", "adapt", "pool", "ens"])
    ap.add_argument("--zb", default="uniform:20"); ap.add_argument("--coarse", type=int, default=3); ap.add_argument("--fine", default="5")
    ap.add_argument("--zc", default=""); ap.add_argument("--gates", default="free", choices=["free", "surprise"]); ap.add_argument("--gate-init", type=float, default=0.1)
    ap.add_argument("--gate-init-high", type=float, default=None); ap.add_argument("--gate-split", type=float, default=134.75); ap.add_argument("--gate-high-side", default="late")
    ap.add_argument("--adopts", default="1,2,4"); ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--mu", type=float, default=0.01); ap.add_argument("--l2", type=float, default=0.01)
    ap.add_argument("--mu-anneal", type=float, default=0.0, help="ramp the budget from 0 to mu over this fraction of the run")
    ap.add_argument("--pool2", action="store_true"); ap.add_argument("--detbranch", action="store_true"); ap.add_argument("--latent", action="store_true")
    ap.add_argument("--db-l2", type=float, default=1.0); ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--init", default="J_s0"); ap.add_argument("--src", type=int, default=1); ap.add_argument("--from-run", default="")
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--shots", type=int, default=768); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval-every", type=int, default=100); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--map-w", type=float, default=4.0); ap.add_argument("--slope-w", type=float, default=3.0)
    a = ap.parse_args()
    out = os.path.join(RUNS, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already finished"); return
    log = Logger(os.path.join(out, "log.txt"))
    torch.manual_seed(a.seed)
    D = C.V5Data()
    tr = D.torch("train"); va = D.torch("val_nb")
    if a.smoke:
        va = {k: v[:6] for k, v in va.items()}
    model, sp, init, src, miss = build_model(a, D)
    args = dict(vars(a)); args["spec"] = sp; args["init_resolved"] = init; args["src_resolved"] = src
    opt = make_opt(model)
    gen = torch.Generator().manual_seed(a.seed + 100)
    state = dict(step=0, elapsed=0.0, hist=[], best=float("inf"), best_step=-1, last_ck=0.0, skipped=0, t_step=[])
    ck_path, best_path = os.path.join(CK, f"{a.name}.pt"), os.path.join(CK, f"{a.name}_best.pt")

    def save(path):
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state, gen=gen.get_state(), args=args), path)

    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; gen.set_state(ck["gen"].cpu())
        log(f"[{a.name}] RESUMED at step {state['step']} ({state['elapsed'] / 60:.1f} min)")
    else:
        log(f"[{a.name}] spec {json.dumps({k: (v if k != 'zb' else f'{len(v) - 1} layers') for k, v in sp.items()})} | init {init} route {src} | params {model.n_params():,} | "
            f"GFLOPs/case@1024 {model.flops_per_case() / 1e9:.1f} | missing at load {miss}")
        C.jdump(dict(args=args), os.path.join(out, "config.json"))
    shots = 8 if a.smoke else a.shots
    bs = 2 if a.smoke else a.batch
    n_tr = tr["seeds"].shape[0]
    if not state["hist"]:
        vs, vm = val_eval(model, va, 8 if a.smoke else EVAL_SHOTS)
        state["hist"].append(dict(step=0, val_spec=vs, val_map=vm)); state["best"], state["best_step"] = vs + vm, 0; save(best_path)
        log(f"[{a.name}] step 0 | VAL spec {vs:.4f} map {vm:.4f}")
    t0 = time.time() - state["elapsed"]
    run, bank = {}, None
    while state["step"] < a.steps:
        ts = time.time()
        frac = state["step"] / a.steps
        mult = 1.0 if frac < 0.7 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.7) / 0.3))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        if bank is None or state["step"] % 200 == 0:
            bank = model.draw_bank(shots, gen)
        bi = torch.randint(0, n_tr, (bs,), generator=gen).to(DEV)
        z, kl = None, None
        if sp.get("latent"):
            z, kl, _ = model.encode(tr["spec"][bi], sample=True)
        model.train()
        o = model(tr["seeds"][bi], tr["idx"][bi], bank, z=z, n_traj=16, use_ckpt=False)
        ls = rmse(o["spec"], tr["spec"][bi]); lm = rmse(o["map"], tr["map"][bi])
        lsl = rmse(torch.gradient(o["spec"], dim=1)[0], torch.gradient(tr["spec"][bi], dim=1)[0])
        mu = a.mu * (min(1.0, frac / a.mu_anneal) if a.mu_anneal > 0 else 1.0)
        loss = ls + a.map_w * lm + a.slope_w * lsl + sum(model.penalties().values()) + LAM_DEL * sum(model.del_terms(o)) + model.v9_penalty()
        loss = loss + mu * o["budget"] + a.l2 * o["fine_l2"]
        if "cons" in o:
            loss = loss + 0.1 * o["cons"].mean(0).sum()
        terms = dict(s=ls.item(), m=lm.item(), budget=float(o["budget"]), fl2=float(o["fine_l2"]))
        if "db_l2" in o:
            loss = loss + a.db_l2 * o["db_l2"]; terms["db"] = o["db_l2"].item()
        if kl is not None:
            loss = loss + a.kl * kl; terms["kl"] = kl.item()
        opt.zero_grad(set_to_none=True)
        ok = bool(torch.isfinite(loss)); sq = 0.0
        if ok:
            loss.backward()
            for g in opt.param_groups:
                p = g["params"][0]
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
            for k, v in terms.items():
                run[k] = run.get(k, 0.0) + v
            run["n"] = run.get("n", 0) + 1
        else:
            opt.zero_grad(set_to_none=True); state["skipped"] += 1
        state["step"] += 1
        state["t_step"].append(time.time() - ts)
        el = time.time() - t0; state["elapsed"] = el
        if state["step"] % a.eval_every == 0 or state["step"] >= a.steps:
            model.eval()
            vs, vm = val_eval(model, va, 8 if a.smoke else EVAL_SHOTS)
            n = max(run.get("n", 0), 1); b = model.base
            with torch.no_grad():
                js = model.jitter_sigmas()
            rec = dict(step=state["step"], t_min=el / 60, val_spec=vs, val_map=vm, gP0=b.gP0().item(), noise_db=b.noise_db.item(), seed_db=b.seed_db.item(),
                       jit=[float(js[0]), float(js[1])], grad_norm=math.sqrt(sq), skipped=state["skipped"], **{"train_" + k: v / n for k, v in run.items() if k != "n"})
            extra = ""
            if "gates" in o:
                gm = o["gates"].detach().mean((0, 2)).cpu().numpy(); rec["gate_seg"] = gm.round(3).tolist(); extra += f" | gates by segment {np.round(gm, 2).tolist()}"
            if "exp_steps" in o:
                em = o["exp_steps"].detach().mean((0, 2)).cpu().numpy(); rec["exp_steps_seg"] = em.round(3).tolist(); extra += f" | E[sub-steps] by segment {np.round(em, 2).tolist()}"
            for k_ in ("db", "kl"):
                if "train_" + k_ in rec:
                    extra += f" | {k_} {rec['train_' + k_]:.4f}"
            state["hist"].append(rec); run = {}
            if math.isfinite(vs + vm) and vs + vm < state["best"]:
                state["best"], state["best_step"] = vs + vm, state["step"]; save(best_path)
            log(f"[{a.name}] step {state['step']} t={el / 60:.1f}m ({np.median(state['t_step'][-a.eval_every:]):.2f}s/step) | train spec {rec['train_s']:.4f} map {rec['train_m']:.4f} "
                f"| VAL spec {vs:.4f} map {vm:.4f} | gP0 {rec['gP0']:.2f} noise {rec['noise_db']:.1f}dB seed {rec['seed_db']:.1f}dB jit {rec['jit'][0]:.2f} |g| {math.sqrt(sq):.2e} "
                f"skip {state['skipped']} | budget {rec['train_budget']:.3f} fine-l2 {rec['train_fl2']:.2e}{extra}")
            C.jdump(state["hist"], os.path.join(out, "history.json"))
        if el - state["last_ck"] >= 600:
            state["last_ck"] = el; save(ck_path)
    save(ck_path)
    finalize(a, args, sp, init, src, model, D, va, state, out, log)


@torch.no_grad()
def usage(model, va, shots=256, seed=2024, B=10):
    """Gate / resolution usage and the online surprise on the val cases (means over cases)."""
    if getattr(model, "v10", {}).get("mode") not in ("cfr", "adapt"):
        return None
    bank = model.draw_bank(shots, torch.Generator().manual_seed(seed))
    G, S, E = [], [], []
    for i in range(0, va["seeds"].shape[0], B):
        o = model(va["seeds"][i:i + B], va["idx"][i:i + B], bank)
        S.append(o["surprise"].cpu())
        if "gates" in o:
            G.append(o["gates"].cpu())
        if "pi" in o:
            G.append(o["pi"].cpu()); E.append(o["exp_steps"].cpu())
    r = dict(surprise=torch.cat(S).mean(0).numpy().tolist())
    if model.v10["mode"] == "cfr":
        r["gates"] = torch.cat(G).mean(0).numpy().tolist()
    else:
        r["pi"] = torch.cat(G).mean(0).numpy().tolist(); r["exp_steps"] = torch.cat(E).mean(0).numpy().tolist()
    return r


def sizes(model, va, n=8):
    """Branch output RMS and learned-filter deviation, per metre of fibre, and the DEL residual (val)."""
    bank = model.draw_bank(64, torch.Generator().manual_seed(11))
    with torch.enable_grad():
        o = model(va["seeds"][:n], va["idx"][:n], bank, n_traj=16, want_stats=True)
        dels = [float(d) for d in o["dels"]]
    res = dict(del_res=float(np.mean(dels)) if dels else None)
    per = []
    for ri, r in enumerate(model.groutes):
        dzm = (r.dz * 1000).cpu().numpy()
        oo = o["ops"][ri]
        band = model.base.band_idx
        dev = torch.complex(oo["cr"], (oo["Keff"] - model.base.Knom[None, :]) * r.dz[:, None] + oo["ci"]).index_select(-1, band)
        frms = (dev.abs() ** 2).mean(-1).sqrt().detach().cpu().numpy()
        per.append(dict(K=r.K, filter_dev_per_m=float((frms).sum() / dzm.sum()), filter_dev_per_layer=frms.tolist()))
    st = o.get("branch_stats") or []
    if st and model.v10["mode"] == "single":
        r = model.groutes[0]; dzm = (r.dz * 1000).cpu().numpy()
        rms = np.array([math.sqrt(float(v)) for _, v in st]); ks = [k for k, _ in st]
        per[0].update(branch_rms_per_m=float(rms.sum() / dzm.sum()), branch_rms_per_layer=rms.tolist(), branch_layers=ks)
    res["routes"] = per
    return res


def finalize(a, args, sp, init, src, model, D, va, state, out, log):
    model.load_state_dict(torch.load(os.path.join(CK, f"{a.name}_best.pt"), map_location=DEV, weights_only=False)["model"])
    model.eval()
    mean = D.train_mean("train"); van = {k: v.cpu().numpy() for k, v in va.items()}
    shots = 64 if a.smoke else 1024
    fin = dict(name=a.name, args=args, spec=sp, init=init, src=src, steps=state["step"], best_step=state["best_step"], minutes=state["elapsed"] / 60,
               sec_per_step=float(np.median(state["t_step"])) if state["t_step"] else None, skipped=state["skipped"],
               params=model.n_params(), gflops_per_case=model.flops_per_case(1024) / 1e9, n_layers=[r.K for r in model.groutes] if hasattr(model, "groutes") else [rt.K for rt in model.routes],
               peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None)
    if sp.get("latent"):
        g = torch.Generator().manual_seed(2024 + 77)
        P_s, P_m = [], []
        for k in range(8):                                                                 # seeds-only: mean over 8 prior draws
            zz = (torch.randn(va["seeds"].shape[0], 3, generator=g).to(DEV) * model.lat_sd)
            s_, m_ = C7.predict(model, va["seeds"], va["idx"], max(shots // 8, 8), 2024 + k, z=zz)
            P_s.append(s_); P_m.append(m_)
        ps, pm = np.mean(P_s, 0), np.mean(P_m, 0)
        with torch.no_grad():
            zd, _, mu = model.encode(va["spec"], sample=False)
        ds, dm = C7.predict(model, va["seeds"], va["idx"], shots, 2024, z=zd)
        fin["val_nb_diagnostic"], _ = C9.metrics(ds, dm, van, mean)
        fin["latents"] = dict(z_val=zd.cpu().numpy().tolist(), mu_val=mu.cpu().numpy().tolist(), rms_prior_sd=(mu ** 2).mean(0).sqrt().cpu().numpy().tolist())
        np.savez_compressed(os.path.join(out, "predictions_diagnostic.npz"), val_spec=ds, val_map=dm.astype(np.float32))
    else:
        ps, pm = C7.predict(model, va["seeds"], va["idx"], shots, 2024)
    fin["val_nb"], _ = C9.metrics(ps, pm, van, mean)
    np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=ps, val_map=pm.astype(np.float32))
    fin["usage"] = usage(model, va, 32 if a.smoke else 256)
    try:
        fin["sizes"] = sizes(model, va, 2 if a.smoke else 8) if hasattr(model, "groutes") else {}
    except Exception as e:
        fin["sizes"] = dict(error=repr(e))
    with torch.no_grad():
        b = model.base; js = model.jitter_sigmas()
        fin["learned"] = dict(gP0=b.gP0().item(), noise_db=b.noise_db.item(), seed_db=b.seed_db.item(), jit=[float(js[0]), float(js[1])])
    C.jdump(fin, os.path.join(out, "final.json"))
    m = fin["val_nb"]
    extra = f" | diagnostic {fin['val_nb_diagnostic']['spec_rmse']:.4f} / {fin['val_nb_diagnostic']['map_rmse']:.4f}" if "val_nb_diagnostic" in fin else ""
    log(f"[{a.name}] FINAL best step {state['best_step']}/{state['step']}: VAL spec {m['spec_rmse']:.4f} map {m['map_rmse']:.4f} skill {m['map_skill']:+.4f} "
        f"pattern {m['pattern_corr']:.3f} | params {fin['params']:,} GFLOPs/case {fin['gflops_per_case']:.1f} | {fin['sec_per_step']:.2f} s/step | "
        f"DEL {fin['sizes'].get('del_res')} | peak {fin['peak_mem_gb']} GB{extra}")


if __name__ == "__main__":
    main()
