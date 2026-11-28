"""v7 S2 / S3 training: fine-tune the BASE (v6 pooled-shots network, seed 0) with its branch frozen.

    python src/train_v7.py --name A_s0 --arm A          # control
    python src/train_v7.py --name W_s0 --arm W          # map loss x 4 (the user's test)
    python src/train_v7.py --name B_s0 --arm B          # + difference loss (2 pairs x 256 shots)
    python src/train_v7.py --name C_s0 --arm C          # + variance matching (8 cases x 128 shots)
    python src/train_v7.py --name D_s0 --arm D          # B + C, map loss in Fisher-z space (4 pairs x 128 shots)
    python src/train_v7.py --name E_s0 --arm E          # S2 winner + field-proportional line noise, noise prior
    python src/train_v7.py --name F_s0 --arm F          # E + case-level latent conditions
3,000 steps, the S1 input condition (results_v7/input_condition.json), selection on the 70 non-band
val cases by val spectrum + map error (512 shots, every 100 steps).  E and F start from the S2 winner
(results_v7/s2_winner.json) and keep its loss.  Resumes from its checkpoint.
"""
import os, sys, json, time, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
import train_v5 as T
from train_v5 import LR, LR_NEW, LAM_DEL, CLIP, atomic_save, rmse, Logger
from v7_common import V7, CK7, DEV

LOSS = dict(A=dict(), W=dict(map_w=4.0), B=dict(diff=True, pairs=2, shots=256), C=dict(var=True, B=8, shots=128),
            D=dict(diff=True, var=True, fisher=True, pairs=4, shots=128),
            C2=dict(var=True, var_w=30.0, B=8, shots=128), WS=dict(map_w=4.0, slope_w=3.0), N=dict(noise_shift=-10.0), N2=dict(noise_shift=-10.0, diff=True, pairs=2, shots=256))   # added after S1b: input noise pinned 10 dB lower
KL_W = 0.01
EVAL_SHOTS, FINAL_SHOTS = 512, 1024
WINNER = os.path.join(V7, "s2_winner.json")


def make_opt(model, enc_lr=1e-3):
    groups = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = n.split(".")[-1]
        if n.startswith("encoder."):
            lr = enc_lr
        elif key in ("line_a", "line_p", "jit_log", "jit_u"):
            lr = 1e-2
        elif key in ("det_k", "fine_p", "fine_g"):
            lr = 2e-3
        elif key in ("bW1", "bb1", "bW2", "bb2"):        # v9: branch fine-tuned at 0.3 x its v5 learning rate
            lr = 0.3 * LR["branch"]
        elif key in LR_NEW:
            lr = LR_NEW[key]
        elif key in LR:
            lr = LR[key]
        else:
            raise KeyError(n)
        groups.append(dict(params=[p], lr=lr, base_lr=lr, name=n))
    return torch.optim.Adam(groups, betas=(0.9, 0.99))


def partners(seeds, tol=0.15):
    s = seeds[:, :2].cpu().numpy()
    out = []
    for i in range(len(s)):
        j = np.nonzero((np.abs(s[:, 0] - s[i, 0]) < tol) & (np.abs(s[:, 1] - s[i, 1]) < tol))[0]
        out.append(j[j != i])
    return out


def fisher(m):
    return torch.atanh((2 * m - 1).clamp(-0.999, 0.999))


def build(a, D, state=None, state_cap=0.05):
    line, latent = a["arm"] in ("E", "F", "F2", "JE"), a["arm"] in ("F", "F2")
    model = C7.build_v7(D, cond=a.get("cond") or C7.load_cond(), line=line, latent=latent, jit_cap=0.01 if line else None, state=state, state_cap=state_cap)
    if LOSS[a["loss_arm"]].get("noise_shift"):                 # pinned input noise: level and shape do not train
        model.base.noise_db.requires_grad_(False); model.base.noise_shape.requires_grad_(False)
        if state is None and a.get("fresh"):
            with torch.no_grad():
                model.base.noise_db.add_(LOSS[a["loss_arm"]]["noise_shift"])
    if a["arm"] in ("J", "JB", "JN", "JE"):                           # v8: learnable DFT trace jitter (shift, stretch) in pixels
        model.jit_log = torch.nn.Parameter(torch.log(torch.tensor([0.3, 0.1], device=DEV)))
    if a["arm"] == "JB":                                       # v8: branch trainable again
        for n_, p_ in model.named_parameters():
            if n_.split(".")[-1] in ("bW1", "bb1", "bW2", "bb2"):
                p_.requires_grad_(True)
    if a["arm"] == "F2":
        model.z_clip = 2.0                                     # latents limited to +-2 prior sd
    if a["arm"] == "V9":                                       # v9: options on top of the v8 trace shift
        opts = a.get("opts") or []
        P_ = torch.nn.Parameter
        model.jit_log = P_(torch.log(torch.tensor([0.3, 0.1], device=DEV)))
        if "branch" in opts:
            for n_, p_ in model.named_parameters():
                if n_.split(".")[-1] in ("bW1", "bb1", "bW2", "bb2"):
                    p_.requires_grad_(True)
        if "sinc" in opts:
            model.icond["shape"] = "sinc"
        if "ase1" in opts:
            model.ase1 = True
        if "det" in opts:
            model.det_k = P_(torch.zeros(9, device=DEV)); model.jit_u = P_(torch.log(torch.tensor(0.2, device=DEV)))
        if "drift" in opts:
            model.fine_p = P_(torch.zeros(96, device=DEV)); model.fine_g = P_(torch.zeros(96, device=DEV))
        if state is not None:                                  # parameters added after build_v7 loaded the state
            with torch.no_grad():
                for k_ in ("jit_log", "det_k", "jit_u", "fine_p", "fine_g"):
                    if k_ in state and getattr(model, k_, None) is not None:
                        getattr(model, k_).copy_(state[k_].to(DEV))
    return model


def val_eval(model, va):
    ps, pm = C7.predict(model, va["seeds"], va["idx"], EVAL_SHOTS, 999)
    return float(np.sqrt(((ps - va["spec"].cpu().numpy()) ** 2).mean())), float(np.sqrt(((pm - va["map"].cpu().numpy()) ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--arm", required=True, choices=["A", "W", "B", "C", "D", "C2", "N", "N2", "E", "F", "F2", "J", "JB", "JN", "JE", "V9"])
    ap.add_argument("--opts", default=""); ap.add_argument("--train-set", default="train")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=100); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--loss-arm", default=None); ap.add_argument("--init", default=None)
    a = ap.parse_args()
    global EVAL_SHOTS, FINAL_SHOTS
    if a.smoke:
        EVAL_SHOTS, FINAL_SHOTS = 8, 64
    out = os.path.join(V7, "runs", a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already finished"); return
    log = Logger(os.path.join(out, "log.txt"))
    torch.manual_seed(a.seed)
    D = C.V5Data()
    if a.train_set != "train":
        import v9_common as C9x
        C9x.add_train6k(D)
    tr = D.torch(a.train_set); va = D.torch("val_nb")
    if a.smoke:
        va = {k: v[:6] for k, v in va.items()}
    args = vars(a)
    args["opts"] = [o for o in a.opts.split(",") if o]
    args["cond"] = C7.load_cond()
    state0, state_cap = None, 0.05
    if a.arm in ("E", "F", "F2", "J", "JB", "JN", "JE", "V9"):
        w = json.load(open(WINNER, encoding="utf-8")) if os.path.exists(WINNER) else dict(arm="A", run=None)
        args["loss_arm"] = a.loss_arm or w["arm"]; args["init"] = a.init or w["run"]
    else:
        args["loss_arm"] = a.arm
    if args["init"]:
        ck0 = torch.load(os.path.join(CK7, f"{args['init']}_best.pt"), map_location=DEV, weights_only=False)
        state0 = ck0["model"]
        state_cap = 0.01 if ck0["args"]["arm"] in ("E", "F", "F2", "JE") else 0.05      # pump-jitter cap the state was saved under
    L = LOSS[args["loss_arm"]]
    shots = 8 if a.smoke else L.get("shots", 256)
    model = build(dict(args, fresh=True), D, state0, state_cap)
    if "reg" in args["opts"]:                                   # v9: targets with each acquisition's own offset removed
        import v9_common as C9
        rp = os.path.join(C9.V9, "reg_" + str(args["init"]) + "_" + a.train_set + ("_smoke" if a.smoke else "") + ".npz")
        if not os.path.exists(rp):
            model.eval(); ps_, pm_ = C7.predict(model, tr["seeds"], tr["idx"], 8 if a.smoke else 256, 4242); model.train()
            np.savez(rp, shift=C9.align(ps_, pm_, tr["spec"].cpu().numpy())[2])
        sh_ = np.load(rp)["shift"]
        Wn = C9.WM[np.searchsorted(C9.SHIFTS, np.round(-sh_, 2))]          # move each target back by its fitted offset
        sp_ = np.einsum("nij,nj->ni", Wn, tr["spec"].cpu().numpy().astype(np.float64))
        R_ = Wn @ (2 * tr["map"].cpu().numpy().astype(np.float64) - 1) @ Wn.transpose(0, 2, 1)
        dg_ = np.sqrt(np.clip(np.einsum("nii->ni", R_), 1e-9, None)); R_ = R_ / (dg_[:, :, None] * dg_[:, None, :])
        tr = dict(tr, spec=torch.as_tensor(sp_, dtype=torch.float32, device=DEV), map=torch.as_tensor((R_ + 1) / 2, dtype=torch.float32, device=DEV))
        print("registered targets: RMS shift %.2f px" % float(np.sqrt((sh_ ** 2).mean())), flush=True)
    opt = make_opt(model, 1e-4 if a.arm == "F2" else 1e-3)
    gen = torch.Generator().manual_seed(a.seed + 100)
    state = dict(step=0, elapsed=0.0, hist=[], gn=[], best=float("inf"), best_step=-1, last_ck=0.0, skipped=0, t_step=[])
    ck_path, best_path = os.path.join(CK7, f"{a.name}.pt"), os.path.join(CK7, f"{a.name}_best.pt")

    def save(path):
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state, gen=gen.get_state(), args=args), path)

    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]; gen.set_state(ck["gen"].cpu())
        log(f"[{a.name}] RESUMED at step {state['step']} ({state['elapsed'] / 60:.1f} min)")
    else:
        npar = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"[{a.name}] {args} | loss {L} | shots {shots} | trainable params {npar}")
        C.jdump(dict(args=args, loss=L, kl_w=KL_W), os.path.join(out, "config.json"))
    part = partners(tr["seeds"]) if L.get("diff") else None
    has = np.nonzero([len(p) > 0 for p in part])[0] if part is not None else None
    if part is not None and state["step"] == 0:
        log(f"[{a.name}] pairs: {len(has)} of {len(part)} training cases have a partner within 0.15 nm (median {int(np.median([len(p) for p in part]))} partners)")
    if a.arm in ("E", "F", "F2", "JE"):
        from train_v4 import regime_penalty, noise_levels_db
    msk = torch.as_tensor(C7.OFF, device=DEV)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if not state["hist"]:
        vs, vm = val_eval(model, va)
        state["hist"].append(dict(step=0, val_spec=vs, val_map=vm))
        log(f"[{a.name}] step 0 | VAL spec {vs:.4f} map {vm:.4f}")
        if a.arm not in ("E", "F", "F2"):
            save(best_path); state["best"], state["best_step"] = vs + vm, 0       # the starting state is a candidate
    t0 = time.time() - state["elapsed"]
    run = {}
    bank = None
    n_tr = tr["seeds"].shape[0]
    while state["step"] < a.steps:
        ts = time.time()
        frac = state["step"] / a.steps
        mult = 1.0 if frac < 0.7 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.7) / 0.3))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        if bank is None or state["step"] % 200 == 0:
            bank = model.draw_bank(shots, gen)
        if L.get("diff"):
            npair = 1 if a.smoke else L["pairs"]
            ii = has[torch.randint(0, len(has), (npair,), generator=gen).numpy()]
            jj = np.array([part[i][int(torch.randint(0, len(part[i]), (1,), generator=gen))] for i in ii])
            bi = torch.tensor(np.concatenate([ii, jj]), device=DEV)
        else:
            bi = torch.randint(0, n_tr, (2 if a.smoke else L.get("B", 4),), generator=gen).to(DEV)
        z, kl = None, None
        if model.latent_on:
            z, kl, _ = model.encode(tr["spec"][bi], sample=a.arm != "F2")
        o = model(tr["seeds"][bi], tr["idx"][bi], bank, z=z, n_traj=16, use_ckpt=False)
        tm = tr["map"][bi]
        ls = rmse(o["spec"], tr["spec"][bi])
        lm_plain = rmse(o["map"], tm)
        lm = 0.5 * rmse(fisher(o["map"])[:, msk], fisher(tm)[:, msk]) if L.get("fisher") else L.get("map_w", 1.0) * lm_plain
        dels = model.del_terms(o)
        loss = ls + lm + sum(model.penalties().values()) + LAM_DEL * sum(dels) + 0.1 * o["cons"].mean(0).sum()
        if hasattr(model, "v9_penalty"):
            loss = loss + model.v9_penalty()
        terms = dict(s=ls.item(), m=lm_plain.item())
        if L.get("slope_w"):                                   # v8: loss on the slope of the mean spectrum (feeds the jitter term)
            lsl = rmse(torch.gradient(o["spec"], dim=1)[0], torch.gradient(tr["spec"][bi], dim=1)[0])
            loss = loss + L["slope_w"] * lsl; terms["slope"] = lsl.item()
        if L.get("diff"):
            h = bi.shape[0] // 2
            d = (o["map"][:h] - o["map"][h:]) - (tm[:h] - tm[h:])
            ld = torch.sqrt((d[:, msk] ** 2).mean()); loss = loss + ld; terms["diff"] = ld.item()
        if L.get("var"):
            # the model's batch variance includes finite-shot sampling noise of each correlation; remove its
            # expectation (1 - r^2)^2 / (4 (S_eff - 1)), S_eff = shots / sum_r w_r^2 for the weighted pool
            w_ = torch.softmax(model.pool_logits.detach(), 0)
            s_eff = shots / float((w_ ** 2).sum())
            nv = ((1 - (2 * o["map"].detach() - 1) ** 2) ** 2 / (4 * max(s_eff - 1, 1.0)))[:, msk].mean()
            sm = torch.sqrt((o["map"][:, msk].var(0, unbiased=True).mean() - nv).clamp_min(1e-8)); sd_ = torch.sqrt(tm[:, msk].var(0, unbiased=True).mean())
            lv = F.relu(0.78 * sd_ - sm) ** 2; loss = loss + L.get("var_w", 1.0) * lv; terms["var"] = lv.item(); terms["std_m"] = sm.item(); terms["std_d"] = sd_.item()
        if a.arm in ("E", "F", "F2", "JE"):
            lp = regime_penalty(model.base, "prior")["noise_prior"]; loss = loss + lp; terms["nprior"] = lp.item()
        if kl is not None:
            loss = loss + KL_W * kl; terms["kl"] = kl.item()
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
        state["gn"].append([state["step"], math.sqrt(sq) if ok else float("nan")])
        state["step"] += 1
        state["t_step"].append(time.time() - ts)
        el = time.time() - t0; state["elapsed"] = el
        if state["step"] % a.eval_every == 0 or state["step"] >= a.steps:
            vs, vm = val_eval(model, va)
            n = max(run.get("n", 0), 1)
            b = model.base
            with torch.no_grad():
                rec = dict(step=state["step"], t_min=el / 60, val_spec=vs, val_map=vm, gP0=b.gP0().item(), noise_db=b.noise_db.item(), seed_db=b.seed_db.item(),
                           pjit=b.pjit().item(), det_noise=torch.exp(b.log_det_noise).item(), grad_norm=math.sqrt(sq), skipped=state["skipped"],
                           pool_w=[round(float(x), 3) for x in torch.softmax(model.pool_logits, 0).cpu().numpy()], **{"train_" + k: v / n for k, v in run.items() if k != "n"})
            extra = ""
            if model.line_on:
                sa, sp = model.line_sigmas()
                rec["line_a"], rec["line_p"] = sa.detach().cpu().numpy().round(4).tolist(), sp.detach().cpu().numpy().round(4).tolist()
                with torch.no_grad():
                    na, nw = noise_levels_db(b)
                rec["noise_ase_db"], rec["noise_white_db"] = float(na), float(nw)
                extra += f" | line amp {rec['line_a']} phase {rec['line_p']} | noise ASE {float(na):.1f} white {float(nw):.1f} dB(photons)"
            if "train_kl" in rec:
                extra += f" | KL {rec['train_kl']:.3f}"
            for k in ("diff", "var", "std_m", "std_d"):
                if "train_" + k in rec:
                    extra += f" | {k} {rec['train_' + k]:.4f}"
            state["hist"].append(rec); run = {}
            tot = vs + vm
            if math.isfinite(tot) and tot < state["best"]:
                state["best"], state["best_step"] = tot, state["step"]; save(best_path)
            log(f"[{a.name}] step {state['step']} t={el / 60:.1f}m ({np.mean(state['t_step'][-a.eval_every:]):.2f}s/step) | train spec {rec['train_s']:.4f} map {rec['train_m']:.4f} "
                f"| VAL spec {vs:.4f} map {vm:.4f} | gP0 {rec['gP0']:.2f} noise {rec['noise_db']:.1f}dB seed {rec['seed_db']:.1f}dB pjit {rec['pjit']:.4f} "
                f"|g| {math.sqrt(sq):.2e} skip {state['skipped']} | pool {rec['pool_w']}{extra}")
            C.jdump(state["hist"], os.path.join(out, "history.json"))
        if el - state["last_ck"] >= 600:
            state["last_ck"] = el; save(ck_path)
    save(ck_path)
    finalize(a, args, model, D, va, state, out, log)


def finalize(a, args, model, D, va, state, out, log):
    best_path = os.path.join(CK7, f"{a.name}_best.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=DEV, weights_only=False)["model"])
    model.eval()
    mean = D.train_mean("train")
    groups = C7.build_groups(D, n_groups=6, n_max=24, n_min=24) if not a.smoke else C7.build_groups(D, n_groups=2, n_max=6, n_min=6)
    if model.latent_on:
        pf = lambda sd, ix, shots, ns: C7.predict_prior(model, sd, ix, shots, ns)
    else:
        pf = lambda sd, ix, shots, ns: C7.predict(model, sd, ix, shots, ns)
    met, (ps, pm) = C7.structure_metrics(pf, va, groups, mean, shots=FINAL_SHOTS, n_g=len(groups), n_m=24)
    np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=ps, val_map=pm.astype(np.float32))
    g = np.asarray(state["gn"], dtype=np.float64)
    b = model.base
    fin = dict(name=a.name, arm=a.arm, args=args, steps=state["step"], best_step=state["best_step"], minutes=state["elapsed"] / 60,
               sec_per_step=float(np.median(state["t_step"])) if state["t_step"] else None, val_nb=met, grad=C.grad_stats(g[:, 1]) if len(g) else None,
               skipped=state["skipped"], peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None)
    with torch.no_grad():
        fin["learned"] = dict(gP0=float(b.gP0()), noise_db=float(b.noise_db), seed_db=float(b.seed_db), pjit=float(b.pjit()), det_noise=float(torch.exp(b.log_det_noise)),
                              pool_w=torch.softmax(model.pool_logits, 0).cpu().numpy().tolist())
        if model.line_on:
            from train_v4 import noise_levels_db
            sa, sp = model.line_sigmas(); na, nw = noise_levels_db(b)
            fin["learned"].update(line_amp_pump=float(sa[0]), line_amp_seed=float(sa[1]), line_phase_pump=float(sp[0]), line_phase_seed=float(sp[1]),
                                  noise_ase_db_photons=float(na), noise_white_db_photons=float(nw))
    if model.latent_on:
        s2, m2, zs = C7.predict_enc(model, va["seeds"], va["idx"], va["spec"], FINAL_SHOTS, 2024)
        pc = C.per_case(s2, m2, va["spec"].cpu().numpy(), va["map"].cpu().numpy(), mean["spec"], mean["map"])
        fin["val_nb_diagnostic"] = dict(C.summarize(pc), case_std=C7.case_std(m2))
        fin["latent"] = dict(z_std=zs.tolist(), idx=va["idx"].cpu().numpy().astype(int).tolist(), seeds=va["seeds"].cpu().numpy().tolist(),
                             map_rmse_seeds_only=np.sqrt(((pm - va["map"].cpu().numpy()) ** 2).mean((1, 2))).tolist(), map_rmse_diagnostic=np.sqrt(pc["map_mse"]).tolist(),
                             spec_rmse_seeds_only=np.sqrt(((ps - va["spec"].cpu().numpy()) ** 2).mean(1)).tolist(), prior_sd=C7.PRIOR_SD)
        np.savez_compressed(os.path.join(out, "predictions_diagnostic.npz"), val_spec=s2, val_map=m2.astype(np.float32))
    C.jdump(fin, os.path.join(out, "final.json"))
    extra = f" | diagnostic mode {fin['val_nb_diagnostic']['spec_rmse']:.4f} / {fin['val_nb_diagnostic']['map_rmse']:.4f}" if model.latent_on else ""
    log(f"[{a.name}] FINAL best step {state['best_step']}/{state['step']}: VAL spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} skill {met['map_skill']:+.4f} "
        f"| case_std {met['case_std']:.4f} (target 0.075) phase {met['phase_sens']:.4f} (data 0.072) flip ratio {met['flip_ratio']:.2f}{extra} "
        f"| grad median {fin['grad']['median']:.3g} >1e3 {100 * fin['grad']['frac_gt_1e3']:.1f}% | {fin['sec_per_step']:.2f} s/step | peak {fin['peak_mem_gb']} GB")


if __name__ == "__main__":
    main()
