"""Staged training of the physics-structured MI network with checkpoint/resume.

Usage (normally called from run_all.py):
    python src/train.py --name A --variant A --budget-min 120
"""
import os, sys, json, time, math, argparse, copy
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("MI_RES", os.path.join(ROOT, "results"))
CKPT = os.path.join(RES, "checkpoints")
DEV = os.environ.get("MI_DEV", "cuda")   # v4: MI_DEV=cpu for CPU-only code tests while a GPU job runs

LR = dict(det_resp=1e-2, det_shift=3e-3, bg=2e-3, log_det_noise=1e-2, log_pjit=1e-2, pdrift_coef=3e-3, log_gP0=3e-3, noise_db=0.05, noise_shape=1e-2, seed_db=0.03, log_scale=1e-2,
          gain_coef=1e-2, disp_corr=3e-3, gamma_corr=1e-3, log_det_fwhm=2e-3,
          seed_lam_corr=0.02, branch=5e-4, c_wr=2e-5, c_wi=2e-5, c_rho=5e-4,
          edge_lam=3e-3, log_edge_w=1e-2)


CLIP = 1.0  # per-tensor gradient-norm clip


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.5)
    raise RuntimeError("could not save " + path)


def draw_xi(M, N, gen, dtype=torch.complex64, P=82):
    """Noise bank: N input-noise columns + P detector-noise columns (real part used)."""
    re = torch.randn(M, N + P, generator=gen)
    im = torch.randn(M, N + P, generator=gen)
    return (torch.complex(re, im) / math.sqrt(2)).to(dtype).to(DEV)


def rmse(a, b):
    return torch.sqrt(((a - b) ** 2).mean())


@torch.no_grad()
def evaluate(model, split, n_shots=512, seed=999, B=8, keep=False):
    gen = torch.Generator().manual_seed(seed)
    xi = draw_xi(n_shots, model.cfg.N, gen)
    specs, maps = [], []
    n = split["seeds"].shape[0]
    for i in range(0, n, B):
        o = model(split["seeds"][i:i + B], split["idx"][i:i + B], xi, use_ckpt=False)
        specs.append(o["spec"]); maps.append(o["map"])
    spec = torch.cat(specs); mp = torch.cat(maps)
    r = dict(spec_rmse=rmse(spec, split["spec"]).item(), map_rmse=rmse(mp, split["map"]).item())
    # per-case errors
    r["spec_rmse_per_case"] = torch.sqrt(((spec - split["spec"]) ** 2).mean(1)).tolist()
    r["map_rmse_per_case"] = torch.sqrt(((mp - split["map"]) ** 2).mean((1, 2))).tolist()
    if keep:
        r["pred_spec"] = spec.cpu().numpy()
        r["pred_map"] = mp.cpu().numpy()
    return r


@torch.no_grad()
def del_monitor(model, split, n=4, shots=16):
    """Relative DEL residual (closed form) on a few val cases, for monitoring only."""
    gen = torch.Generator().manual_seed(31)
    xi = draw_xi(shots, model.cfg.N, gen)
    o = model(split["seeds"][:n], split["idx"][:n], xi, n_traj=shots, use_ckpt=False)
    U = o["U"]
    D = model.del_residual_analytic(U, o["pd"])
    scale = ((U[2:] - U[:-2]).abs() ** 2).mean() / (2 * model.dz) ** 2
    return ((D.abs() ** 2).mean() / scale).item()


def fit_scale(model, split, n_shots=256, B=8):
    """Closed-form global spectral scale + background offset (least squares)."""
    gen = torch.Generator().manual_seed(7)
    xi = draw_xi(n_shots, model.cfg.N, gen)
    with torch.no_grad():
        model.bg.zero_()
        X, Y = [], []
        for i in range(0, split["seeds"].shape[0], B):
            o = model(split["seeds"][i:i + B], split["idx"][i:i + B], xi, use_ckpt=False)
            X.append(o["spec"].reshape(-1)); Y.append(split["spec"][i:i + B].reshape(-1))
        X = torch.cat(X).double(); Y = torch.cat(Y).double()
        A = torch.stack([X, torch.ones_like(X)], 1)
        sol = torch.linalg.lstsq(A, Y[:, None]).solution.ravel()
        a, b = float(sol[0]), float(sol[1])
        if a <= 0:
            a, b = float((X * Y).sum() / (X * X).sum()), 0.0
        model.log_scale += math.log(a)
        model.bg.fill_(b)


def build_optimizer(model):
    groups = []
    named = dict(model.named_parameters())
    for n, p in named.items():
        if not p.requires_grad:
            continue
        key = n.split(".")[0]
        if key == "branches":
            lr, grp = LR["branch"], "branch"
        else:
            lr = LR[key]
            grp = [g for g, ps in model.param_groups().items() if any(p is q for q in ps)][0]
        groups.append(dict(params=[p], lr=lr, base_lr=lr, grp=grp, name=n))
    return torch.optim.Adam(groups, betas=(0.9, 0.99))


def set_lrs(opt, active, mult):
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * mult if g["grp"] in active else 0.0


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        line = time.strftime("%H:%M:%S ") + s
        print(line, flush=True)
        self.f.write(line + "\n"); self.f.flush()


def run(name, variant, budget_min, stages, init_from=None, del_lambda=0.0, B=8,
        cfg_over=None, eval_every_min=6.0, ckpt_every_min=30.0, n_shots=256,
        refresh=200, seed=0, eval_shots=512, final_shots=1024, notes="",
        max_steps=None, eval_every_steps=None, train_n=None):
    """v2: if max_steps is given the budget (stages, LR schedule, stop) is counted in optimiser
    steps, so concurrent jobs sharing the GPU do not change what a run computes; budget_min is
    then only a wall-clock safety cap.  The test split is never touched here (locked)."""
    out = os.path.join(RES, name)
    os.makedirs(out, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print(f"[{name}] already finished, skipping")
        return json.load(open(os.path.join(out, "final.json")))
    log = Logger(os.path.join(out, "log.txt"))
    with open(os.path.join(out, "train.pid"), "w") as fpid:
        fpid.write(str(os.getpid()))
    torch.manual_seed(seed)
    ds = Dataset()
    tr_name = ds.big_train(train_n) if train_n else "train"
    tr = ds.torch_split(tr_name, DEV)
    va = ds.torch_split("val", DEV)
    cfg = PhysConfig(**(cfg_over or {}))
    model = MIModel(cfg, ds.wl, variant=variant, device=DEV)
    ck_path = os.path.join(CKPT, f"{name}.pt")
    best_path = os.path.join(CKPT, f"{name}_best.pt")
    opt = build_optimizer(model)
    state = dict(step=0, elapsed=0.0, hist=[], best_val=float("inf"), best_step=-1,
                 stage_log=[], last_eval=-1e9, last_eval_step=0, last_ckpt=0.0, gn=[])
    gen = torch.Generator().manual_seed(seed + 100)
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        gen.set_state(ck["gen"])
        log(f"[{name}] RESUMED at step {state['step']} elapsed {state['elapsed']/60:.1f} min")
    else:
        if init_from:
            src_path = init_from if init_from.endswith(".pt") else os.path.join(CKPT, f"{init_from}_best.pt")
            src = torch.load(src_path, map_location=DEV, weights_only=False)
            missing, unexpected = model.load_state_dict(src["model"], strict=False)
            log(f"[{name}] init from {src_path} (step {src.get('step')}); new params: {len(missing)} tensors "
                f"{[m for m in missing if not m.startswith('branches')][:8]}")
        else:
            fit_scale(model, tr)
        if not cfg.shift_trainable:
            with torch.no_grad():
                model.det_shift.fill_(cfg.det_shift_init)   # fixed axis overrides any loaded value
        log(f"[{name}] variant={variant} budget={budget_min}min steps={max_steps} B={B} shots={n_shots} "
            f"layers={cfg.n_layers} dz={cfg.L/cfg.n_layers*1000:.2f}m del_lambda={del_lambda} seed={seed} "
            f"train={tr_name} ({tr['seeds'].shape[0]} cases) det_shift={float(model.det_shift):+.3f} "
            f"(trainable={cfg.shift_trainable}) edge={cfg.edge_filter} stages={stages} {notes}")
        with open(os.path.join(out, "config.json"), "w") as f:
            json.dump(dict(name=name, variant=variant, budget_min=budget_min, stages=stages,
                           init_from=init_from, del_lambda=del_lambda, B=B, n_shots=n_shots,
                           refresh=refresh, cfg=cfg.__dict__, lr=LR, notes=notes, seed=seed,
                           max_steps=max_steps, eval_every_steps=eval_every_steps,
                           train_n=train_n or int(tr["seeds"].shape[0])), f, indent=1)

    budget = budget_min * 60.0
    # stage boundaries as cumulative fractions of the budget
    fr = np.cumsum([s["frac"] for s in stages])
    n_tr = tr["seeds"].shape[0]
    xi = None
    xi_step = -10 ** 9
    t_start = time.time() - state["elapsed"]
    params = [p for p in model.parameters()]
    run_spec = run_map = run_del = 0.0
    nrun = 0
    n_traj = cfg.n_traj_shots if del_lambda > 0 else 0

    def save_ckpt():
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state,
                         gen=gen.get_state()), ck_path)

    def is_done(el):
        if max_steps is not None and state["step"] >= max_steps:
            return True
        return el >= budget

    def cur_frac(el):
        return state["step"] / max_steps if max_steps is not None else el / budget

    while True:
        el = time.time() - t_start
        state["elapsed"] = el
        if is_done(el):
            break
        frac = cur_frac(el)
        si = int(np.searchsorted(fr, frac, side="right"))
        si = min(si, len(stages) - 1)
        st = stages[si]
        if not state["stage_log"] or state["stage_log"][-1]["stage"] != si:
            state["stage_log"].append(dict(stage=si, step=state["step"], elapsed=el, desc=st))
            log(f"[{name}] -> stage {si}: {st}")
        # lr schedule: cosine decay to 0.1x over last 30% of the total budget
        mult = 1.0 if frac < 0.7 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.7) / 0.3))
        set_lrs(opt, st["groups"], mult)
        if state["step"] - xi_step >= refresh or xi is None:
            xi = draw_xi(n_shots, cfg.N, gen)
            xi_step = state["step"]
        bi = torch.randint(0, n_tr, (B,), generator=gen).to(DEV)
        o = model(tr["seeds"][bi], tr["idx"][bi], xi, n_traj=n_traj)
        ls = rmse(o["spec"], tr["spec"][bi])
        lm = rmse(o["map"], tr["map"][bi])
        loss = ls + st["w_map"] * lm
        pens = model.correction_penalty()
        loss = loss + sum(pens.values())
        if variant in ("B", "ABC"):
            loss = loss + 1e-6 * sum((p ** 2).sum() for p in model.branches.parameters())
        if n_traj:
            dpen, _ = model.del_residual(o["U"], o["pd"])
            loss = loss + del_lambda * dpen
            run_del += dpen.item()
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            log(f"[{name}] non-finite loss at step {state['step']}, skipped")
            state["step"] += 1
            continue
        loss.backward()
        # per-tensor clipping over ACTIVE parameters only; frozen params get no grad (Adam skips them)
        sq = 0.0
        sqg = {}
        finite = True
        for g_ in opt.param_groups:
            for p_ in g_["params"]:
                if p_.grad is None:
                    continue
                if g_["lr"] == 0.0:
                    p_.grad = None
                    continue
                n_ = p_.grad.norm()
                if not torch.isfinite(n_):
                    finite = False
                    break
                sq += float(n_) ** 2
                sqg[g_["grp"]] = sqg.get(g_["grp"], 0.0) + float(n_) ** 2
                if n_ > CLIP:
                    p_.grad.mul_(CLIP / n_)
        gn = torch.tensor(math.sqrt(sq))
        # per-step pre-clip gradient norms (total and per group) for the DEL experiment
        state["gn"].append([state["step"], math.sqrt(sq) if finite else float("nan"),
                            math.sqrt(sqg.get("free", 0.0)), math.sqrt(sqg.get("branch", 0.0)),
                            math.sqrt(sqg.get("calib", 0.0)), math.sqrt(sqg.get("corr", 0.0)),
                            float(ls.item()), float(lm.item())])
        if finite:
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
            log(f"[{name}] non-finite grad at step {state['step']}, skipped")
        state["step"] += 1
        run_spec += ls.item(); run_map += lm.item(); nrun += 1

        el = time.time() - t_start
        if eval_every_steps is not None:
            due = state["step"] - state["last_eval_step"] >= eval_every_steps
        else:
            due = el - state["last_eval"] >= eval_every_min * 60
        if due or is_done(el):
            state["last_eval"] = el
            state["last_eval_step"] = state["step"]
            ev = evaluate(model, va, n_shots=eval_shots)
            tot = ev["spec_rmse"] + ev["map_rmse"]
            dmon = del_monitor(model, va)
            rec = dict(del_mon=dmon, step=state["step"], t_min=el / 60, stage=si,
                       train_spec=run_spec / max(nrun, 1), train_map=run_map / max(nrun, 1),
                       train_del=run_del / max(nrun, 1) if n_traj else None,
                       val_spec=ev["spec_rmse"], val_map=ev["map_rmse"],
                       gP0=float(model.gP0()), noise_db=float(model.noise_db),
                       seed_db=float(model.seed_db), det_fwhm=float(torch.exp(model.log_det_fwhm)),
                       det_noise=float(torch.exp(model.log_det_noise)), pjit=float(model.pjit()),
                       det_shift=float(model.det_shift),
                       grad_norm=float(gn))
            state["hist"].append(rec)
            run_spec = run_map = run_del = 0.0; nrun = 0
            # model selection only once the map is in the loss (stage with w_map>0)
            if st["w_map"] > 0 and tot < state["best_val"]:
                state["best_val"] = tot
                state["best_step"] = state["step"]
                atomic_save(dict(model=model.state_dict(), step=state["step"], val=ev), best_path)
            log(f"[{name}] step {state['step']} t={el/60:.1f}m stage {si} | train spec {rec['train_spec']:.4f} "
                f"map {rec['train_map']:.4f}" + (f" del {rec['train_del']:.2e}" if n_traj else "") +
                f" | VAL spec {ev['spec_rmse']:.4f} map {ev['map_rmse']:.4f} | DELmon {dmon:.2e} | gP0 {rec['gP0']:.2f} "
                f"noise {rec['noise_db']:.1f}dB seed {rec['seed_db']:.1f}dB det {rec['det_fwhm']:.3f} "
                f"dnoise {rec['det_noise']:.2e} pjit {rec['pjit']:.2e} shift {rec['det_shift']:+.3f} |g| {float(gn):.2e}")
            json.dump(state["hist"], open(os.path.join(out, "history.json"), "w"), indent=1)
            np.save(os.path.join(out, "gradnorms.npy"), np.asarray(state["gn"], dtype=np.float64))
        if el - state["last_ckpt"] >= ckpt_every_min * 60:
            state["last_ckpt"] = el
            save_ckpt()
            log(f"[{name}] checkpoint saved (step {state['step']})")

    save_ckpt()
    # ---------------- final evaluation of best state ----------------
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEV, weights_only=False)["model"])
    fv = evaluate(model, va, n_shots=final_shots, seed=2024, keep=True)
    np.savez_compressed(os.path.join(out, "predictions.npz"),
                        val_spec=fv.pop("pred_spec"), val_map=fv.pop("pred_map"))
    np.save(os.path.join(out, "gradnorms.npy"), np.asarray(state["gn"], dtype=np.float64))
    params = model.summary()
    params["gamma_eff_z"] = model.gamma_eff().tolist()
    params["noise_psd_db"] = (10 * torch.log10(model.noise_psd())).tolist()
    json.dump(params, open(os.path.join(out, "learned_params.json"), "w"), indent=1)
    final = dict(name=name, variant=variant, steps=state["step"], best_step=state["best_step"],
                 train_minutes=state["elapsed"] / 60, seed=seed, train_n=int(tr["seeds"].shape[0]),
                 val_spec_rmse=fv["spec_rmse"], val_map_rmse=fv["map_rmse"],
                 val_per_case_spec=fv["spec_rmse_per_case"], val_per_case_map=fv["map_rmse_per_case"],
                 del_lambda=del_lambda, final_shots=final_shots, stage_log=state["stage_log"],
                 test="locked: computed once by final_eval.py")
    json.dump(final, open(os.path.join(out, "final.json"), "w"), indent=1)
    try:
        os.remove(os.path.join(out, "train.pid"))
    except OSError:
        pass
    log(f"[{name}] FINAL (best step {state['best_step']}, {final_shots} shots): VAL spec {fv['spec_rmse']:.4f} "
        f"map {fv['map_rmse']:.4f} | test locked")
    return final


STAGES_A = [
    dict(frac=0.15, groups=["calib"], w_map=0.0, desc="spectrum only"),
    dict(frac=0.30, groups=["calib"], w_map=1.0, desc="+map"),
    dict(frac=0.55, groups=["calib", "corr"], w_map=1.0, desc="+corrections"),
]
STAGES_B = [dict(frac=1.0, groups=["calib", "corr", "branch"], w_map=1.0, desc="A+cone branch")]
STAGES_C = [dict(frac=1.0, groups=["calib", "corr", "free"], w_map=1.0, desc="free layers")]
STAGES_ABC = [dict(frac=1.0, groups=["calib", "corr", "branch", "free"], w_map=1.0,
                   desc="A + cone branch + free filters (+DEL)")]

# v2: A re-fit from the v1 A state under the corrected axis (map in the loss from the start)
STAGES_A2 = [
    dict(frac=0.30, groups=["calib"], w_map=1.0, desc="calib + map (axis fixed)"),
    dict(frac=0.70, groups=["calib", "corr"], w_map=1.0, desc="+corrections"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", default="A")
    ap.add_argument("--budget-min", type=float, default=120)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--del-lambda", type=float, default=0.0)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--layers", type=int, default=154)
    ap.add_argument("--b-switch", type=float, default=1 / 3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--train-n", type=int, default=None)
    ap.add_argument("--det-shift", type=float, default=0.0)
    ap.add_argument("--fix-shift", action="store_true")
    ap.add_argument("--edge", action="store_true")
    ap.add_argument("--phase-only", action="store_true")
    ap.add_argument("--c-l2", type=float, default=0.0)
    ap.add_argument("--stages", default=None)
    ap.add_argument("--freeze-gp0", action="store_true")
    a = ap.parse_args()
    st = dict(A=STAGES_A, B=STAGES_B, C=STAGES_C, ABC=STAGES_ABC, A2=STAGES_A2)[a.stages or a.variant]
    run(a.name, a.variant, a.budget_min, st, init_from=a.init_from, del_lambda=a.del_lambda, B=a.B,
        cfg_over=dict(n_layers=a.layers, b_switch_frac=a.b_switch, det_shift_init=a.det_shift,
                      shift_trainable=not a.fix_shift, edge_filter=a.edge, c_phase_only=a.phase_only,
                      c_l2=a.c_l2, freeze_gP0=a.freeze_gp0),
        seed=a.seed, max_steps=a.steps, eval_every_steps=a.eval_every, train_n=a.train_n)
