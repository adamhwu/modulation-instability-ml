"""v15 4-seed physics: the clean 2-seed physics network (v9 L1_s0 or W_s0, every drift spline held at its training
average) with FOUR seed pulses in the input field, fine-tuned on the 4-seed budget rung.

    python src/v15_phys4.py train --name P4a --init L1_s0 --budget R6k --steps 4000       (GPU queue job)
    python src/v15_phys4.py cache --name P4a --splits R6k val                            (inputs only, 1,024 shots)
The only code change to the physics is the input field: it sums ns = 4 seed pulses (absolute phases) instead of 2
(the 2-seed source is patched: seeds[:, :2] -> seeds[:, :ns], seeds[:, 2:4] -> seeds[:, ns:]).  The case index is not
used: all index splines stay at the constant basis set by v14_common.clean_physics; their coefficients still train,
which only moves the constant.  Loss and optimiser = the v9 L1 recipe (spectrum RMSE + 4 x map RMSE + 3 x slope RMSE
+ the model's penalties; Adam with the v7/v9 learning-rate groups, constant then cosine to 0.1 over the last 30%;
4 cases x 256 shots per step, noise bank redrawn every 200 steps).  Before step 0 the detector gain (log_scale) is set
so that the mean predicted spectrum level matches 64 training cases (the 4-seed spectra have their own normalisation).
Selection: spectrum + map RMSE on the first 100 VAL1k4 cases (512 shots) every 200 steps.
"""
import os, sys, time, math, json, types, inspect, textwrap, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_common as C6
import v7_common as C7
import v13_common as V
import v14_common as W
import v15_common as U
import train_v7 as T7
from train_v5 import LAM_DEL, CLIP
from v5_common import DEV

PD4 = os.path.join(U.V15, "phys4"); os.makedirs(PD4, exist_ok=True)
NB = dict(R6k=71000, val=73000, P3k4=74000, R12kx=75000, R28kx=77000)


def patch_ns(model):
    src = textwrap.dedent(inspect.getsource(C7.MRModelV7._input_field))
    assert "seeds[:, :2]" in src and "seeds[:, 2:4]" in src
    src = src.replace("seeds[:, :2]", "seeds[:, :seeds.shape[1] // 2]").replace("seeds[:, 2:4]", "seeds[:, seeds.shape[1] // 2:]")
    ns = {}; exec(src, C7.__dict__, ns)
    model.base.input_field = types.MethodType(ns["_input_field"], model)
    return model


def build(init, D2, state=None):
    model, fin = W.clean_physics(init, D2)
    patch_ns(model)
    if state is not None:
        model.load_state_dict(state)
    return model


def ckpt(name):
    return os.path.join(PD4, f"{name}_best.pt")


def load_model(name, D2):
    ck = torch.load(ckpt(name), map_location=DEV, weights_only=False)
    model = build(ck["init"], D2, ck["model"]); model.eval()
    return model


def cpath(name, split):
    return os.path.join(U.CA15, f"p4_{name}_{split}.npz")


def load(name, split):
    """R12k / R28k are stored as increments (R6k + R12kx [+ R28kx]) in ladder order."""
    parts = dict(R12k=("R6k", "R12kx"), R28k=("R6k", "R12kx", "R28kx")).get(split, (split,))
    zs = []
    for sp in parts:
        z = np.load(cpath(name, sp)); zs.append({k: z[k] for k in z.files}); z.close()
    return zs[0] if len(zs) == 1 else {k: np.concatenate([z[k] for z in zs]) for k in zs[0]}


@torch.no_grad()
def predict(model, seeds, shots, seed0, B=8, group_banks=False):
    ix = torch.zeros(B, dtype=torch.float32, device=DEV); S_, M_ = [], []
    bank = model.draw_bank(shots, torch.Generator().manual_seed(seed0))
    for g in range(0, seeds.shape[0], B):
        if group_banks:
            bank = model.draw_bank(shots, torch.Generator().manual_seed(seed0 + g // B))
        o = model(seeds[g:g + B], ix[:seeds[g:g + B].shape[0]], bank, use_ckpt=False)
        S_.append(o["spec"].float()); M_.append(o["map"].float())
    return torch.cat(S_), torch.cat(M_)


def rmse(a, b):
    return torch.sqrt(((a - b) ** 2).mean())


def train(a):
    D2 = V.get_data(); E = U.Exp(4)
    out = os.path.join(PD4, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already finished"); return
    torch.manual_seed(a.seed)
    lab = E.labels(a.budget); va_l = E.labels("val")
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device=DEV)
    tr = dict(seeds=t(lab["seeds"]), spec=t(lab["spec"]), map=t(lab["map"]))
    nv = 16 if a.smoke else 100
    va = dict(seeds=t(va_l["seeds"][:nv]), spec=t(va_l["spec"][:nv]), map=t(va_l["map"][:nv]))
    model = build(a.init, D2)
    for n_, p_ in model.named_parameters():                       # v9 'branch' option: the learned branch trains
        if n_.split(".")[-1] in ("bW1", "bb1", "bW2", "bb2"):
            p_.requires_grad_(True)
    shots = 8 if a.smoke else 256
    with torch.no_grad():                                         # gain calibration to the 4-seed spectrum scale
        ps, _ = predict(model, tr["seeds"][:64], shots, 4242)
        r = float(tr["spec"][:64].mean() / ps.mean()); model.base.log_scale.add_(math.log(max(r, 1e-3)))
    print(f"[{a.name}] gain calibration: target/pred mean spectrum ratio {r:.3f}", flush=True)
    opt = T7.make_opt(model)
    gen = torch.Generator().manual_seed(a.seed + 100)
    ix0 = torch.zeros(a.B, dtype=torch.float32, device=DEV)
    hist, best, best_step = [], float("inf"), -1; t0 = time.time(); skipped = 0; run = {}
    es = 8 if a.smoke else 512

    def evaluate(step):
        nonlocal best, best_step
        model.eval(); ps, pm = predict(model, va["seeds"], es, 999); model.train()
        vs, vm = float(rmse(ps, va["spec"])), float(rmse(pm, va["map"]))
        n = max(run.get("n", 0), 1)
        rec = dict(step=step, t_min=(time.time() - t0) / 60, val_spec=vs, val_map=vm, skipped=skipped, **{"train_" + k: v / n for k, v in run.items() if k != "n"})
        hist.append(rec); run.clear()
        if math.isfinite(vs + vm) and vs + vm < best:
            best, best_step = vs + vm, step
            torch.save(dict(model=model.state_dict(), init=a.init, step=step, args=vars(a)), ckpt(a.name) + ".tmp"); os.replace(ckpt(a.name) + ".tmp", ckpt(a.name))
        b_ = model.base
        print(f"[{a.name}] step {step} t={rec['t_min']:.1f}m | train {({k: round(v, 4) for k, v in rec.items() if k.startswith('train_')})} | VAL spec {vs:.4f} map {vm:.4f} "
              f"| gP0 {float(b_.gP0()):.2f} seed {float(b_.seed_db):.1f}dB noise {float(b_.noise_db):.1f}dB skip {skipped}", flush=True)
        U.jdump(hist, os.path.join(out, "history.json"))

    evaluate(0)
    bank = None; n_tr = tr["seeds"].shape[0]
    for step in range(a.steps):
        frac = step / a.steps
        mult = 1.0 if frac < 0.7 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (frac - 0.7) / 0.3))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult * a.lr_mult
        if bank is None or step % 200 == 0:
            bank = model.draw_bank(shots, gen)
        bi = torch.randint(0, n_tr, (a.B,), generator=gen).to(DEV)
        o = model(tr["seeds"][bi], ix0, bank, n_traj=16, use_ckpt=False)
        ls = rmse(o["spec"], tr["spec"][bi]); lm = rmse(o["map"], tr["map"][bi])
        lsl = rmse(torch.gradient(o["spec"], dim=1)[0], torch.gradient(tr["spec"][bi], dim=1)[0])
        loss = ls + 4.0 * lm + 3.0 * lsl + sum(model.penalties().values()) + LAM_DEL * sum(model.del_terms(o)) + 0.1 * o["cons"].mean(0).sum() + model.v9_penalty()
        opt.zero_grad(set_to_none=True)
        ok = bool(torch.isfinite(loss))
        if ok:
            loss.backward()
            for g in opt.param_groups:
                p = g["params"][0]
                if p.grad is None:
                    continue
                n_ = p.grad.norm()
                if not torch.isfinite(n_):
                    ok = False; break
                if n_ > CLIP:
                    p.grad.mul_(CLIP / n_)
        if ok:
            opt.step()
            for k, v in (("s", ls.item()), ("m", lm.item()), ("slope", lsl.item())):
                run[k] = run.get(k, 0.0) + v
            run["n"] = run.get("n", 0) + 1
        else:
            opt.zero_grad(set_to_none=True); skipped += 1
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            evaluate(step + 1)
    U.jdump(dict(name=a.name, init=a.init, budget=a.budget, steps=a.steps, best_step=best_step, best=best, minutes=(time.time() - t0) / 60, hist=hist), os.path.join(out, "final.json"))
    print(f"[{a.name}] done: best val spec+map {best:.4f} at step {best_step}, {(time.time() - t0) / 60:.1f} min", flush=True)


def cache(a):
    D2 = V.get_data(); E = U.Exp(4)
    model = load_model(a.name, D2)
    for split in a.splits:
        p = cpath(a.name, split)
        if os.path.exists(p):
            print(split, "exists"); continue
        idx = np.asarray(E.idx[split] if split in E.idx else U.sets4()[split]); seeds = np.asarray(E.D.seeds[idx], dtype=np.float64)
        perm = np.random.default_rng(1519).permutation(len(idx)); t0 = time.time()
        sd = torch.as_tensor(seeds[perm], dtype=torch.float32, device=DEV)
        S_, M_ = [], []
        for c in range(0, len(idx), 800):
            ps, pm = predict(model, sd[c:c + 800], C6.SHOTS, NB[split] + c // 8, group_banks=True)
            S_.append(ps.cpu().numpy()); M_.append(pm.cpu().numpy().astype(np.float16))
            print(f"[{a.name} {split}] {c + 800}/{len(idx)} | {(time.time() - t0) / 60:.1f} min", flush=True)
        inv = np.argsort(perm)
        np.savez(p + ".tmp.npz", spec=np.concatenate(S_)[inv].astype(np.float32), map=np.concatenate(M_)[inv], seeds=seeds, idx=idx); os.replace(p + ".tmp.npz", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("train", "cache"))
    ap.add_argument("--name", default="P4a"); ap.add_argument("--init", default="L1_s0"); ap.add_argument("--budget", default="R6k")
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--eval-every", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--B", type=int, default=4); ap.add_argument("--lr-mult", type=float, default=1.0); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["R6k", "val"])
    a = ap.parse_args()
    train(a) if a.cmd == "train" else cache(a)
