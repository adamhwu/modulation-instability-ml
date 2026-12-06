"""v15 task models for tasks 3-6 (both experiments), clean track, one budget rung.

    python src/v15_tasks.py --exp 2 --task T4 --budget R6k --arch mlp --tag base --heads 0 1 2 3     (GPU queue job)
Tasks: T3 spectrum -> map, T4 map -> spectrum, T56 map -> seeds (one network; T5 = wavelengths, T6 = phase differences).
Architectures (--arch):
  mlp   v14 head: input features (spectrum standardised per pixel; map = top --npc principal components of the training
        maps' strict upper triangle, standardised) -> MLP (--widths) -> output.
  row   map input: transformer over the 82 map ROWS (token i = row i of the standardised map + learned position).
  tok   spectrum input: transformer over the 82 wavelength bins (token = conv stem over standardised spectrum, its
        slope and log-spectrum).
  cnn   map input: 2-D CNN on the standardised map (+ 2 coordinate channels).
  unet  spectrum input, map output: small 2-D U-Net on the outer grid (channels: spectrum features of bin i, of bin j,
        coordinates) + a global vector at the bottleneck; output = train-mean map + symmetric residual (unit diagonal;
        not positive-semidefinite by construction).
Outputs: map = LL^T (k = 82, unit diagonal, valid by construction; starts at the train-mean map), from the pooled vector
(mlp / cnn) or one row of L per token (tok / row); spectrum = linear (bias = train-mean spectrum), per token for
row / tok; seeds = ranked wavelengths + sin, cos of each absolute phase + sin, cos of each pairwise difference.
Losses (--loss): rmse = v14 (root of the batch mean square); c1 = the metric itself: mean per-case RMSE (spectrum,
map), and for seeds mean |wavelength error| / paper5 + mean |wrapped phase-difference error| / (2 pi paper6) + aux.
Selection: VAL1k C1 every 250 steps, best state kept; stop after --patience steps without improvement (never before step 2,000).
--n-train N uses only the first N cases of the rung (learning curves: 2,989 = the v14 set).
--syn BANK mixes one synthetic batch per step (bank made by v15_syn.py); --pre CKPT starts from a stored network.
"""
import os, sys, time, argparse, itertools, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v14_common as W
import v15_common as U
from v4_p1 import trunk, llt_to_map
from v5_common import DEV

TD = os.path.join(U.V15, "tasks"); os.makedirs(TD, exist_ok=True)
SPEC = dict(T3=("spec", "map"), T4=("map", "spec"), T56=("map", "seeds"))
IU = np.triu_indices(82, 1)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


# ------------------------------------------------------------------------------------------------ data on the GPU
def gpu_set(E, split, kin, kout, n=None):
    need_map = "map" in (kin, kout)
    lab = E.labels(split, maps=need_map)
    sl = slice(None) if n is None else slice(0, n)
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a[sl], dtype=np.float32), device=DEV)
    d = dict(spec=t(lab["spec"]), seeds=np.asarray(lab["seeds"])[sl])
    if need_map:
        d["map"] = t(lab["map"])
    d["yseed"] = torch.as_tensor(E.seed_out(d["seeds"]).astype(np.float32), device=DEV)
    return d


def fit_stats(tr, npc):
    """Input / output statistics of the training set (all tensors on the GPU)."""
    st = dict(smu=tr["spec"].mean(0), ssd=tr["spec"].std(0) + 1e-6, yseed_mu=tr["yseed"].mean(0))
    if "map" in tr:
        M = tr["map"]; st["mmu"] = M.mean(0)
        sd = M.std(0); sd[sd < 1e-4] = 1.0; st["mpsd"] = sd                       # diagonal: std 0 -> 1
        u = M[:, IU[0], IU[1]].double(); mu = u.mean(0); uc = u - mu
        C = (uc.T @ uc) / (len(uc) - 1)
        w, Vv = torch.linalg.eigh(C)
        Vt = Vv[:, -npc:].flip(-1).contiguous()
        st["umu"] = mu.float(); st["V"] = Vt.float(); st["msd"] = ((uc @ Vt).std(0) + 1e-6).float()
        del u, uc, C
        r = (2 * st["mmu"] - 1).double(); w, Vv = torch.linalg.eigh(r)
        st["L0"] = (Vv[:, -82:].flip(-1) * torch.sqrt(w[-82:].flip(-1).clamp_min(0))[None]).float()
    return st


# ------------------------------------------------------------------------------------------------ networks
class Block(nn.Module):
    """Pre-norm transformer block with explicit attention (works under torch.vmap)."""

    def __init__(self, d, nhead, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d); self.fc1 = nn.Linear(d, 4 * d); self.fc2 = nn.Linear(4 * d, d); self.nh = nhead; self.drop = drop

    def forward(self, x):
        B, T, d = x.shape; h = self.nh
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, h, d // h).permute(2, 0, 3, 1, 4)
        att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(d // h), -1)
        x = x + F.dropout(self.proj((att @ v).transpose(1, 2).reshape(B, T, d)), self.drop, self.training)
        return x + F.dropout(self.fc2(F.gelu(self.fc1(self.n2(x)))), self.drop, self.training)


class Net(nn.Module):
    def __init__(self, a, kin, kout, st, ns):
        super().__init__()
        self.a, self.kin, self.kout, self.ns = a, kin, kout, ns
        for k, v in st.items():
            self.register_buffer("st_" + k, v.clone())
        arch = a["arch"]; d = a.get("d", 192); self.arch = arch
        self.register_buffer("iu0", torch.as_tensor(IU[0]), persistent=False); self.register_buffer("iu1", torch.as_tensor(IU[1]), persistent=False)
        npair = ns * (ns - 1) // 2; self.d_seed = 3 * ns + 2 * npair
        if arch == "mlp":
            d_in = 82 if kin == "spec" else a["npc"]
            self.body, dv = trunk(d_in, tuple(a["widths"]))
            if a.get("drop", 0) > 0:
                self.body = nn.Sequential(nn.Dropout(a["drop_in"]) if a.get("drop_in") else nn.Identity(), *self.body, nn.Dropout(a["drop"]))
        elif arch in ("row", "tok", "row2", "tok2"):
            if arch.startswith("row"):
                self.inp = nn.Linear(82, d)
            else:
                self.inp = nn.Sequential(nn.Conv1d(3, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=2))
            self.pos = nn.Parameter(0.02 * torch.randn(82, d))
            if arch.endswith("2"):
                self.tf = nn.Sequential(*[Block(d, a.get("nhead", 4), a.get("drop", 0.0)) for _ in range(a.get("layers", 4))])
            else:
                lay = nn.TransformerEncoderLayer(d, a.get("nhead", 4), 4 * d, dropout=a.get("drop", 0.0), batch_first=True, norm_first=True, activation="gelu")
                self.tf = nn.TransformerEncoder(lay, a.get("layers", 4), enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            if kout == "seeds" or (kout == "map" and a.get("vec_out")):
                self.flat = nn.Linear(d, 16); self.body2 = nn.Sequential(nn.Linear(82 * 16, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU()); dv = 1024
            else:
                dv = d
        elif arch == "cnn":
            c = a.get("cw", 48)
            def blk(ci, co, stride):
                return nn.Sequential(nn.Conv2d(ci, co, 3, stride, 1), nn.GroupNorm(8, co), nn.GELU(), nn.Conv2d(co, co, 3, 1, 1), nn.GroupNorm(8, co), nn.GELU())
            self.c1 = nn.Sequential(nn.Conv2d(3, c, 5, 2, 2), nn.GroupNorm(8, c), nn.GELU())                                 # 82 -> 41
            self.c2 = blk(c, 2 * c, 2); self.c3 = blk(2 * c, 4 * c, 2); self.c4 = blk(4 * c, 4 * c, 2)                       # 41 -> 21 -> 11 -> 6
            self.body2 = nn.Sequential(nn.Linear(4 * c * 36, 2048), nn.GELU(), nn.Linear(2048, 1024), nn.GELU()); dv = 1024
            xs = torch.linspace(-1, 1, 82)
            self.register_buffer("coord", torch.stack(torch.meshgrid(xs, xs, indexing="ij"))[None])
        elif arch == "unet":
            c = a.get("cw", 48)
            def cb(ci, co, stride=1):
                return nn.Sequential(nn.Conv2d(ci, co, 3, stride, 1), nn.GroupNorm(8, co), nn.GELU(), nn.Conv2d(co, co, 3, 1, 1), nn.GroupNorm(8, co), nn.GELU())
            self.e1 = nn.Sequential(nn.Conv2d(8, c, 5, 2, 2), nn.GroupNorm(8, c), nn.GELU())          # 82 -> 41
            self.e2 = cb(c, 2 * c, 2); self.e3 = cb(2 * c, 4 * c, 2)                                  # 41 -> 21 -> 11
            self.glob = nn.Sequential(nn.Linear(82, 512), nn.GELU(), nn.Linear(512, 4 * c))
            self.d2 = cb(4 * c + 2 * c, 2 * c); self.d1 = cb(2 * c + c, c)
            self.fin = nn.Sequential(nn.Conv2d(c + 8, c, 3, 1, 1), nn.GELU(), nn.Conv2d(c, 1, 3, 1, 1))
            xs = torch.linspace(-1, 1, 82)
            self.register_buffer("coord", torch.stack(torch.meshgrid(xs, xs, indexing="ij"))[None])
            with torch.no_grad():
                self.fin[-1].weight.zero_(); self.fin[-1].bias.zero_()
            self.register_buffer("eye", torch.eye(82), persistent=False)
            dv = 8
        # ---- outputs
        tokens_out = (arch in ("row", "tok", "row2", "tok2") and kout != "seeds" and not a.get("vec_out"))
        self.tokens_out = tokens_out
        if kout == "map":
            self.out = nn.Linear(dv, 82 if tokens_out else (8 if arch == "unet" else 82 * 82))
        elif kout == "spec":
            self.out = nn.Linear(dv, 1 if tokens_out else 82)
        else:
            self.out = nn.Linear(dv, self.d_seed)
        with torch.no_grad():
            self.out.weight.zero_(); self.out.bias.zero_()

    # ---- input features
    def _vec_in(self, b):
        if self.kin == "spec":
            return (b["spec"] - self.st_smu) / self.st_ssd
        u = b["map"].flatten(1)[:, self.iu0 * 82 + self.iu1]
        return ((u - self.st_umu) @ self.st_V) / self.st_msd

    def _mapstd(self, b):
        return (b["map"] - self.st_mmu) / self.st_mpsd

    def _encode(self, b):
        arch = self.arch; h = None; tok = None
        if arch == "mlp":
            h = self.body(self._vec_in(b)); tok = None
        elif arch in ("row", "row2"):
            tok = self.norm(self.tf(self.inp(self._mapstd(b)) + self.pos))
        elif arch in ("tok", "tok2"):
            s = (b["spec"] - self.st_smu) / self.st_ssd
            ls = torch.log(b["spec"].clamp_min(1e-3)); ls = ls - ls.mean(1, keepdim=True)
            gs = torch.cat([s[:, 1:2] - s[:, 0:1], (s[:, 2:] - s[:, :-2]) / 2, s[:, -1:] - s[:, -2:-1]], 1)          # = torch.gradient
            x = torch.stack([s, gs, ls], 1)
            tok = self.norm(self.tf(self.inp(x).transpose(1, 2) + self.pos))
        elif arch == "cnn":
            x = torch.cat([self._mapstd(b)[:, None], self.coord.expand(b["map"].shape[0], -1, -1, -1)], 1)
            h = self.body2(self.c4(self.c3(self.c2(self.c1(x)))).flatten(1)); tok = None
        elif arch == "unet":
            sp = (b["spec"] - self.st_smu) / self.st_ssd; B = sp.shape[0]
            gs = torch.cat([sp[:, 1:2] - sp[:, 0:1], (sp[:, 2:] - sp[:, :-2]) / 2, sp[:, -1:] - sp[:, -2:-1]], 1)
            ls = torch.log(b["spec"].clamp_min(1e-3)); ls = ls - ls.mean(1, keepdim=True)
            f1 = torch.stack([sp, gs, ls], 1)                                               # (B, 3, 82)
            x = torch.cat([f1[:, :, :, None].expand(-1, -1, -1, 82), f1[:, :, None, :].expand(-1, -1, 82, -1), self.coord.expand(B, -1, -1, -1)], 1)
            h1 = self.e1(x); h2 = self.e2(h1); h3 = self.e3(h2) + self.glob(sp)[:, :, None, None]
            u2 = self.d2(torch.cat([F.interpolate(h3, size=h2.shape[-2:], mode="bilinear", align_corners=False), h2], 1))
            u1 = self.d1(torch.cat([F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False), h1], 1))
            tok = self.fin(torch.cat([F.interpolate(u1, size=(82, 82), mode="bilinear", align_corners=False), x], 1))[:, 0]
        if arch in ("row", "tok", "row2", "tok2") and not self.tokens_out:
            h = self.body2(self.flat(tok).flatten(1))
        return h, tok

    def forward(self, b):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.a.get("amp")) and self.arch != "mlp"):
            h, tok = self._encode(b)
        h = None if h is None else h.float(); tok = None if tok is None else tok.float()
        if self.arch == "unet":
            r = 0.5 * (tok + tok.transpose(1, 2)) * (1 - self.eye)
            return (self.st_mmu[None] + r).clamp(0, 1)
        if self.kout == "map":
            L = self.st_L0[None] + (self.out(tok) if self.tokens_out else self.out(h).view(-1, 82, 82))
            return llt_to_map(L)
        if self.kout == "spec":
            return self.st_smu[None] + (self.out(tok).squeeze(-1) if self.tokens_out else self.out(h))
        return self.st_yseed_mu[None] + self.out(h)


# ------------------------------------------------------------------------------------------------ losses / metrics
def wrap_t(x):
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def seed_parts(y, ns):
    npair = ns * (ns - 1) // 2; o = 3 * ns
    return y[:, :ns], y[:, ns:o], y[:, o:o + npair], y[:, o + npair:o + 2 * npair]


def loss_fn(a, kout, pred, tgt, ns, paper):
    if kout != "seeds":
        if a["loss"] == "rmse":
            return torch.sqrt(((pred - tgt) ** 2).mean())
        return torch.sqrt(((pred - tgt) ** 2).flatten(1).mean(1) + 1e-10).mean()
    if a["loss"] == "rmse":
        return torch.sqrt(((pred - tgt) ** 2).mean())
    lp, ap, sp, cp = seed_parts(pred, ns); lt, at, st_, ct = seed_parts(tgt, ns)
    l_lam = (lp - lt).abs().mean()
    err = torch.atan2(sp * ct - cp * st_, cp * ct + sp * st_ + 1e-8)                      # wrapped (pred - true), any radius
    l_phi = err.abs().mean() / (2 * math.pi)
    rad = ((torch.sqrt(sp ** 2 + cp ** 2 + 1e-8) - 1) ** 2).mean()
    aux = ((ap - at) ** 2).mean()
    wl, wp = a.get("w_lam", 1.0), a.get("w_phi", 1.0)
    return wl * l_lam / (paper["T5"] / 100) + wp * l_phi / (paper["T6"] / 100) + 0.1 * rad + a.get("aux", 0.3) * aux


@torch.no_grad()
def predict_t(net, d, bs=500, tta=None):
    out = []
    for i in range(0, d["spec"].shape[0], bs):
        b = {k: v[i:i + bs] for k, v in d.items() if torch.is_tensor(v)}
        out.append(net(b))
    return torch.cat(out)


def val_metric(E, kout, pred, d, paper):
    """-> (criterion, dict of C1 %)."""
    if kout == "spec":
        c = 100 * float(torch.sqrt(((pred - d["spec"]) ** 2).mean(1)).mean()) * E.f1()
        return c, dict(C1=c)
    if kout == "map":
        c = 100 * float(torch.sqrt(((pred - d["map"]) ** 2).flatten(1).mean(1)).mean())
        return c, dict(C1=c)
    y = pred.cpu().numpy(); r = {}
    for mode in ("diff", "abs"):
        lam, dphi = W.seed_decode(y, E.ns, mode); l, p = U.c1_seeds(E, lam, dphi, d["seeds"])
        r["T5"] = l; r["T6_" + mode] = p
    r["readout"] = "diff" if r["T6_diff"] <= r["T6_abs"] else "abs"; r["T6"] = r["T6_" + r["readout"]]
    return r["T5"] / paper["T5"] + r["T6"] / paper["T6"], r


# ------------------------------------------------------------------------------------------------ synthetic bank
def load_syn(path, E):
    z = np.load(path)
    S = dict(spec=torch.as_tensor(z["spec"], dtype=torch.float32, device=DEV), umap=torch.as_tensor(z["umap"], dtype=torch.float16, device=DEV),
             yseed=torch.as_tensor(E.seed_out(z["seeds"]).astype(np.float32), device=DEV))
    for k in ("rspec", "rmap"):
        if k in z.files:
            S[k] = torch.as_tensor(z[k], dtype=torch.float32 if k == "rspec" else torch.float16, device=DEV)
    S["infl"] = (float(z["infl_s"]), float(z["infl_m"])) if "infl_s" in z.files else (1.0, 1.0)
    z.close()
    return S


def syn_batch(S, n, g):
    i = torch.randint(0, S["spec"].shape[0], (n,), generator=g, device=DEV)
    spec = S["spec"][i]; u = S["umap"][i].float()
    if "rspec" in S:
        j = torch.randint(0, S["rspec"].shape[0], (n,), generator=g, device=DEV)
        spec = spec + S["infl"][0] * S["rspec"][j]; u = (u + S["infl"][1] * S["rmap"][j].float()).clamp(0, 1)
    M = torch.zeros(n, 82, 82, device=DEV); M[:, IU[0], IU[1]] = u; M = M + M.transpose(1, 2); M[:, torch.arange(82), torch.arange(82)] = 1.0
    return dict(spec=spec, map=M, yseed=S["yseed"][i])


# ------------------------------------------------------------------------------------------------ main
def name(a, h):
    return f"E{a['exp']}_{a['task']}_{a['budget']}{'' if not a.get('n_train') else 'n' + str(a['n_train'])}_{a['tag']}_h{h}"


def train_vmap(a, E, kin, kout, tr, va, st, ytr, S, paper, heads):
    """All heads of a family trained together in one process (torch.func.vmap over stacked parameters): each head has
    its own initialisation and its own batches, so the heads are the same independent ensemble members as before."""
    from torch.func import stack_module_state, functional_call
    K = len(heads); nets = []; t0 = time.time()
    for h in heads:
        torch.manual_seed(h); nets.append(Net(a, kin, kout, st, E.ns).to(DEV))
    params, buffers = stack_module_state(nets)
    params = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
    base = nets[0]; del nets
    f = lambda p_, b_, x_: functional_call(base, (p_, b_), (x_,))
    vtrain = torch.vmap(f, in_dims=(0, 0, 0), randomness="different"); veval = torch.vmap(f, in_dims=(0, 0, None))
    plist = list(params.values())
    opt = torch.optim.AdamW(plist, lr=a["lr"], weight_decay=a["wd"])
    lr_at = lambda s_: a["lr"] * (min(1.0, (s_ + 1) / a["warm"]) if a["warm"] else 1.0) * 0.5 * (1 + math.cos(math.pi * s_ / a["steps"]))
    g = torch.Generator(device=DEV).manual_seed(7000 + heads[0])
    n = ytr.shape[0]; nv = va["spec"].shape[0]
    best = [1e9] * K; best_step = [0] * K; best_met = [None] * K; best_state = [None] * K; hist = []
    vkeys = [k for k, v in va.items() if torch.is_tensor(v)]; tkeys = [k for k, v in tr.items() if torch.is_tensor(v)]
    for step in range(a["steps"] + 1):
        if step % 250 == 0:
            base.eval()
            with torch.no_grad():
                pr = torch.cat([veval(params, buffers, {k: va[k][i:i + 250] for k in vkeys}) for i in range(0, nv, 250)], 1)
            base.train(); cs = []
            for k in range(K):
                c, met = val_metric(E, kout, pr[k], va, paper); cs.append(round(c, 4))
                if c < best[k]:
                    best[k], best_step[k], best_met[k] = c, step, met
                    best_state[k] = {nm_: v[k].detach().clone() for nm_, v in params.items()}
            hist.append((step, cs)); del pr
            if step % 5000 == 0:
                print(f"  [{name(a, heads[0])[:-3]} x{K}] step {step} val {cs} | {(time.time() - t0) / 60:.1f} min", flush=True)
            if (all(step - bs_ >= a["patience"] for bs_ in best_step) and step >= 2000) or step == a["steps"]:
                break
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
        bi = torch.randint(0, n, (K, a["bs"]), generator=g, device=DEV)
        b = {k: tr[k][bi] for k in tkeys}
        if a["noise"] > 0 and kin == "map":
            e = torch.randn(b["map"].shape, generator=g, device=DEV) * a["noise"]; e = (e + e.transpose(-1, -2)) / math.sqrt(2)
            b["map"] = b["map"] + e * st["mpsd"]
        out = vtrain(params, buffers, b); yb = ytr[bi]
        loss = sum(loss_fn(a, kout, out[k], yb[k], E.ns, paper) for k in range(K))
        if S is not None:
            sb = syn_batch(S, K * a["bs"], g); sb = {k: v.view(K, a["bs"], *v.shape[1:]) for k, v in sb.items()}
            ys = sb["map"] if kout == "map" else (sb["spec"] if kout == "spec" else sb["yseed"])
            so = vtrain(params, buffers, sb)
            loss = loss + a["wsyn"] * sum(loss_fn(a, kout, so[k], ys[k], E.ns, paper) for k in range(K))
        opt.zero_grad(set_to_none=True); loss.backward()
        sq = sum(p_.grad.flatten(1).pow(2).sum(1) for p_ in plist if p_.grad is not None)
        sc = (5.0 / sq.sqrt().clamp_min(1e-12)).clamp(max=1.0)
        for p_ in plist:
            if p_.grad is not None:
                p_.grad.mul_(sc.view(-1, *[1] * (p_.dim() - 1)))
        opt.step()
    bufs = {k: v for k, v in buffers.items()}
    for k, h in enumerate(heads):
        nm = name(a, h)
        state = dict(best_state[k]); state.update({bn: bv[k].clone() for bn, bv in bufs.items()})
        net = Net(a, kin, kout, st, E.ns).to(DEV); sd_ = net.state_dict(); net.load_state_dict({kk: v for kk, v in state.items() if kk in sd_}); net.eval()
        pv = predict_t(net, va).cpu().numpy()
        torch.save(dict(state=net.state_dict(), a=a, st={kk: v.cpu() for kk, v in st.items()}, ns=E.ns), os.path.join(TD, nm + ".pt"))
        np.save(os.path.join(TD, nm + "_val.npy"), pv.astype(np.float16 if kout == "map" else np.float32))
        U.jdump(dict(name=nm, a=a, h=h, n_train=int(n), best_step=best_step[k], val=best_met[k], crit=best[k], minutes=(time.time() - t0) / 60 / K, vmap=K,
                     hist=[(s_, c_[k]) for s_, c_ in hist]), os.path.join(TD, nm + ".json"))
        print(f"[{nm}] VAL1k {best_met[k]} at step {best_step[k]} | vmap x{K}, {(time.time() - t0) / 60:.1f} min total", flush=True)
        del net
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--task", required=True, choices=list(SPEC)); ap.add_argument("--budget", default="R6k")
    ap.add_argument("--n-train", type=int, default=None); ap.add_argument("--arch", default="mlp"); ap.add_argument("--tag", required=True)
    ap.add_argument("--heads", type=int, nargs="+", default=[0, 1, 2, 3]); ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--patience", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-5); ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--loss", default="rmse", choices=("rmse", "c1")); ap.add_argument("--npc", type=int, default=64); ap.add_argument("--widths", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--d", type=int, default=192); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--nhead", type=int, default=4); ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--drop-in", type=float, default=0.0); ap.add_argument("--vec-out", type=int, default=0); ap.add_argument("--rowpool", type=int, default=1)
    ap.add_argument("--aux", type=float, default=0.3); ap.add_argument("--w-lam", type=float, default=1.0); ap.add_argument("--w-phi", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.0, help="std of Gaussian noise added to the standardised map input (training only)")
    ap.add_argument("--syn", default=None); ap.add_argument("--wsyn", type=float, default=1.0); ap.add_argument("--pre", default=None)
    ap.add_argument("--ema", type=float, default=0.0); ap.add_argument("--cw", type=int, default=48); ap.add_argument("--amp", type=int, default=1); ap.add_argument("--vmap", type=int, default=0)
    a = vars(ap.parse_args())
    E = U.Exp(a["exp"]); kin, kout = SPEC[a["task"]]; paper = U.PAPER[a["exp"]]
    todo = [h for h in a["heads"] if not os.path.exists(os.path.join(TD, name(a, h) + ".json"))]
    if not todo:
        print("all done"); return
    tr, va = gpu_set(E, a["budget"], kin, kout, a["n_train"]), gpu_set(E, "val", kin, kout)
    st = fit_stats(tr, a["npc"])
    ytr = tr["map"] if kout == "map" else (tr["spec"] if kout == "spec" else tr["yseed"])
    S = load_syn(a["syn"], E) if a["syn"] else None
    n = ytr.shape[0]
    print(f"[{a['task']} exp{a['exp']} {a['budget']}] train {n}, val {va['spec'].shape[0]}, arch {a['arch']}, loss {a['loss']}", flush=True)
    if a["vmap"] and not a["pre"] and not a["ema"]:
        train_vmap(a, E, kin, kout, tr, va, st, ytr, S, paper, todo); todo = []
    for h in todo:
        nm = name(a, h)
        torch.manual_seed(h); t0 = time.time()
        net = Net(a, kin, kout, st, E.ns).to(DEV)
        if a["pre"]:
            ck0 = torch.load(os.path.join(TD, a["pre"].replace("{h}", str(h)) + ".pt"), map_location=DEV, weights_only=False)
            net.load_state_dict({k: v for k, v in ck0["state"].items() if not k.startswith("st_")}, strict=False)
        g = torch.Generator(device=DEV).manual_seed(h + 1)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a["lr"], weight_decay=a["wd"])
        lr_at = lambda s: a["lr"] * (min(1.0, (s + 1) / a["warm"]) if a["warm"] else 1.0) * 0.5 * (1 + math.cos(math.pi * s / a["steps"]))
        ema = {k: v.clone() for k, v in net.state_dict().items()} if a["ema"] else None
        best, best_state, best_step, best_met, hist = 1e9, None, 0, None, []
        for step in range(a["steps"] + 1):
            if step % 250 == 0:
                net.eval()
                if ema is not None and step > 0:
                    live = {k: v.clone() for k, v in net.state_dict().items()}; net.load_state_dict(ema)
                c, met = val_metric(E, kout, predict_t(net, va), va, paper)
                if c < best and step > 0 or best_state is None:
                    best, best_step, best_met = c, step, met; best_state = {k: t.clone() for k, t in net.state_dict().items()}
                if ema is not None and step > 0:
                    net.load_state_dict(live)
                net.train(); hist.append((step, round(c, 4)))
                if step % 5000 == 0:
                    print(f"  [{nm}] step {step} val {met} | {(time.time() - t0) / 60:.1f} min", flush=True)
                if (step - best_step >= a["patience"] and step >= 2000) or step == a["steps"]:
                    break
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step)
            bi = torch.randint(0, n, (a["bs"],), generator=g, device=DEV)
            b = {k: v[bi] for k, v in tr.items() if torch.is_tensor(v)}
            if a["noise"] > 0 and kin == "map":
                e = torch.randn(b["map"].shape, generator=g, device=DEV) * a["noise"]; e = (e + e.transpose(1, 2)) / math.sqrt(2)
                b["map"] = b["map"] + e * net.st_mpsd
            loss = loss_fn(a, kout, net(b), ytr[bi], E.ns, paper)
            if S is not None:
                sb = syn_batch(S, a["bs"], g)
                ys = sb["map"] if kout == "map" else (sb["spec"] if kout == "spec" else sb["yseed"])
                loss = loss + a["wsyn"] * loss_fn(a, kout, net(sb), ys, E.ns, paper)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(a["ema"]).add_(v, alpha=1 - a["ema"])
                        else:
                            ema[k].copy_(v)
        net.load_state_dict(best_state); net.eval()
        pv = predict_t(net, va).cpu().numpy()
        torch.save(dict(state=best_state, a=a, st={k: v.cpu() for k, v in st.items()}, ns=E.ns), os.path.join(TD, nm + ".pt"))
        np.save(os.path.join(TD, nm + "_val.npy"), pv.astype(np.float16 if kout == "map" else np.float32))
        U.jdump(dict(name=nm, a=a, h=h, n_train=int(n), best_step=best_step, val=best_met, crit=best, minutes=(time.time() - t0) / 60, hist=hist), os.path.join(TD, nm + ".json"))
        print(f"[{nm}] VAL1k {best_met} at step {best_step} | {(time.time() - t0) / 60:.1f} min", flush=True)
        del net, opt; torch.cuda.empty_cache()
    # ensemble of the stored heads on VAL1k
    hs = [h for h in a["heads"] if os.path.exists(os.path.join(TD, name(a, h) + "_val.npy"))]
    ys = np.mean([np.load(os.path.join(TD, name(a, h) + "_val.npy")).astype(np.float32) for h in hs], 0)
    c, met = val_metric(E, kout, torch.as_tensor(ys, device=DEV), va, paper)
    U.jdump(dict(a=a, n_heads=len(hs), val=met, crit=c), os.path.join(TD, name(a, 0)[:-3] + "_ens.json"))
    print(f"[{name(a, 0)[:-3]} ens{len(hs)}] VAL1k {met}", flush=True)


@torch.no_grad()
def predict(nm, E, lab):
    """Stored network -> numpy prediction for labels dict (uses only the task's input)."""
    ck = torch.load(os.path.join(TD, nm + ".pt"), map_location=DEV, weights_only=False)
    a = ck["a"]; kin, kout = SPEC[a["task"]]
    net = Net(a, kin, kout, {k: v.to(DEV) for k, v in ck["st"].items()}, ck["ns"]).to(DEV); net.load_state_dict(ck["state"]); net.eval()
    d = {kin: torch.as_tensor(np.ascontiguousarray(lab[kin], dtype=np.float32), device=DEV)}
    n = d[kin].shape[0]; out = []
    for i in range(0, n, 500):
        out.append(net({k: v[i:i + 500] for k, v in d.items()}).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    main()
