"""v13 heads for tasks 3-6 with the v9 bridge recipe, trained on the 2,989 training cases only.

    python src/v13_heads.py --head H3b --heads 0 1 2 3 4 5 6 7         (GPU queue job)
Heads ('c' = the paper's input only; 'b' = bridge: seeds + frozen physics + the measured input, more information
than the paper's network gets):
  H3c   spectrum -> map           LL^T head (k = 82, initialised at the train-mean map), no physics
  H3b   seeds + spectrum -> map   v9 bridge 'sum' head: normalise(diag(a) R_phys diag(a) + L L^T), seed-exchange
                                  symmetric, physics base W_s0 or L1_s0 (8 heads each)
  H4c   map -> spectrum           MLP head (v4 trunk 256-512-1024-2048), output starts at the train-mean spectrum
  H4b   seeds + map -> spectrum   physics spectrum + residual head, seed-exchange symmetric, W_s0 / L1_s0
  H56c  map -> seeds              MLP head -> (l1n, l2n, sin dphi, cos dphi) of the wavelength-ranked seeds
Measured inputs: spectrum standardised per pixel (train statistics); map = the 3,321 strict-upper-triangle values of
(rho+1)/2 projected on the top 64 principal components of the training maps (standardised).
Training (v9 bridge protocol): AdamW 1e-3, weight decay 1e-5, batch 64, cosine over 30,000 steps, evaluation every
250 steps on the 70 non-band val cases, best state kept, stop 6,000 steps after it.
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v9_common as C9
import v6_bridge as B6
import v13_common as V
from v4_p1 import feats, trunk, mean_init
from v5_common import DEV

HD = os.path.join(V.V13, "heads")
os.makedirs(HD, exist_ok=True)
HEADS = dict(H3c=dict(out="map", inp=("spec",), phys=False), H3b=dict(out="map", inp=("seeds", "spec"), phys=True),
             H4c=dict(out="spec", inp=("map",), phys=False), H4b=dict(out="spec", inp=("seeds", "map"), phys=True),
             H56c=dict(out="seeds", inp=("map",), phys=False))
PHYS_SPLIT = dict(train="train", val_nb="val_nb", test="test", band="band", P3k="v13P", v13P="v13P")
IU = np.triu_indices(82, 1)
N_PC = 64


class Feats:
    """Input features, fitted on the training labels."""

    def __init__(self, tr):
        self.smu, self.ssd = tr["spec"].mean(0), tr["spec"].std(0) + 1e-6
        mu_ = tr["map"][:, IU[0], IU[1]].astype(np.float64)
        self.mmu = mu_.mean(0)
        _, _, Vh = np.linalg.svd(mu_ - self.mmu, full_matrices=False)
        self.mV = Vh[:N_PC].T.copy()
        self.msd = ((mu_ - self.mmu) @ self.mV).std(0) + 1e-6
        sd = np.asarray(tr["seeds"]); self.lmu, self.lsd = float(sd[:, :2].mean()), float(sd[:, :2].std())

    def state(self):
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_state(cls, st):
        o = cls.__new__(cls); o.__dict__.update(st); return o

    def spec(self, s):
        return (np.asarray(s) - self.smu) / self.ssd

    def map(self, m):
        return ((np.asarray(m)[:, IU[0], IU[1]].astype(np.float64) - self.mmu) @ self.mV) / self.msd

    def build(self, inp, lab):
        """-> list of 1 (no seeds) or 2 (both seed orders) tensors (n, d)."""
        other = [getattr(self, k)(lab[k]) for k in inp if k != "seeds"]
        other = torch.tensor(np.concatenate(other, 1), dtype=torch.float32, device=DEV)
        if "seeds" not in inp:
            return [other]
        sd = torch.tensor(np.asarray(lab["seeds"]), dtype=torch.float32, device=DEV)
        mu, s = torch.tensor(self.lmu, device=DEV), torch.tensor(self.lsd, device=DEV)
        return [torch.cat([feats(z, mu, s), other], 1) for z in (sd, sd[:, [1, 0, 3, 2]])]


class MapNet(nn.Module):
    def __init__(self, d_in, L0, mode):
        super().__init__()
        self.head = B6.Head(d_in, L0, mode=mode)

    def forward(self, xs, mphys=None):
        rphys = None if mphys is None else 2 * mphys - 1
        return sum(self.head(x, rphys)[1] for x in xs) / len(xs)


class VecNet(nn.Module):
    def __init__(self, d_in, d_out, bias0):
        super().__init__()
        self.body, d = trunk(d_in)
        self.out = nn.Linear(d, d_out)
        with torch.no_grad():
            self.out.weight.zero_(); self.out.bias.copy_(bias0)

    def forward(self, xs, base=None):
        r = sum(self.out(self.body(x)) for x in xs) / len(xs)
        return r if base is None else base + r


def seeds_out(D, seeds):
    lam, dphi = V.seed_targets(D, seeds)
    return np.concatenate([lam, np.sin(dphi)[:, None], np.cos(dphi)[:, None]], 1)


def load_split(D, split, cfg, run=None, labels_needed=True):
    """Labels (as model inputs and targets) + physics statistics of one split."""
    lab = V.labels(D, D.idx[split], maps=True)
    out = dict(lab=lab)
    if cfg["phys"]:
        c = C9.load_cache(run, PHYS_SPLIT[split]); assert np.array_equal(c["idx"], D.idx[split])
        out["sphys"] = torch.tensor(c["spec"], dtype=torch.float32, device=DEV); out["mphys"] = torch.tensor(c["map"], dtype=torch.float32, device=DEV)
    return out


def build_model(cfg, fe, tr_lab, xs_dim, D):
    if cfg["out"] == "map":
        L0, _ = mean_init({"map": torch.tensor(tr_lab["map"], device=DEV), "spec": torch.tensor(tr_lab["spec"], dtype=torch.float32, device=DEV)}, 82)
        return MapNet(xs_dim, L0, "sum" if cfg["phys"] else "llt").to(DEV)
    if cfg["out"] == "spec":
        b0 = torch.zeros(82) if cfg["phys"] else torch.tensor(tr_lab["spec"].mean(0), dtype=torch.float32)
        return VecNet(xs_dim, 82, b0).to(DEV)
    return VecNet(xs_dim, 4, torch.tensor(seeds_out(D, tr_lab["seeds"]).mean(0), dtype=torch.float32)).to(DEV)


def forward(net, cfg, xs, S, sl=slice(None)):
    x = [t[sl] for t in xs]
    if cfg["out"] == "map":
        return net(x, S["mphys"][sl] if cfg["phys"] else None)
    if cfg["out"] == "spec":
        return net(x, S["sphys"][sl] if cfg["phys"] else None)
    return net(x)


def target(D, cfg, lab):
    if cfg["out"] == "map":
        return torch.tensor(lab["map"], dtype=torch.float32, device=DEV)
    if cfg["out"] == "spec":
        return torch.tensor(lab["spec"], dtype=torch.float32, device=DEV)
    return torch.tensor(seeds_out(D, lab["seeds"]), dtype=torch.float32, device=DEV)


def head_name(head, run, h):
    return f"{head}__{run or 'nophys'}__h{h}"


@torch.no_grad()
def predict(name, D, split):
    """Stored head -> numpy prediction on a split: map (n,82,82) / spec (n,82) / seeds (n,4)."""
    ck = torch.load(os.path.join(HD, name + ".pt"), map_location=DEV, weights_only=False)
    cfg = HEADS[ck["head"]]; fe = Feats.from_state(ck["feats"])
    S = load_split(D, split, cfg, ck["run"])
    xs = fe.build(cfg["inp"], S["lab"])
    net = build_model(cfg, fe, ck["tr_stub"], xs[0].shape[1], D); net.load_state_dict(ck["state"]); net.eval()
    out = [forward(net, cfg, xs, S, slice(a, a + 512)).cpu().numpy() for a in range(0, xs[0].shape[0], 512)]
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, choices=list(HEADS)); ap.add_argument("--heads", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--patience", type=int, default=6000)
    a = ap.parse_args()
    cfg = HEADS[a.head]
    D = V.get_data()
    runs = ("W_s0", "L1_s0") if cfg["phys"] else (None,)
    for run in runs:
        tr, va = load_split(D, "train", cfg, run), load_split(D, "val_nb", cfg, run)
        fe = Feats(tr["lab"])
        xtr, xva = fe.build(cfg["inp"], tr["lab"]), fe.build(cfg["inp"], va["lab"])
        ytr, yva = target(D, cfg, tr["lab"]), target(D, cfg, va["lab"])
        stub = dict(map=tr["lab"]["map"][:0], spec=tr["lab"]["spec"], seeds=tr["lab"]["seeds"])
        stub["map"] = tr["lab"]["map"].mean(0, keepdims=True)                       # mean map is all mean_init needs
        for h in a.heads:
            nm = head_name(a.head, run, h)
            if os.path.exists(os.path.join(HD, nm + ".json")):
                print(nm, "done"); continue
            torch.manual_seed(h); t0 = time.time()
            net = build_model(cfg, fe, stub, xtr[0].shape[1], D)
            g = torch.Generator(device=DEV).manual_seed(h + 1)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
            best, best_state, best_step = 1e9, None, 0
            for step in range(a.steps + 1):
                if step % 250 == 0 or step == a.steps:
                    net.eval()
                    with torch.no_grad():
                        v = float(torch.sqrt(((forward(net, cfg, xva, va) - yva) ** 2).mean()))
                    net.train()
                    if v < best:
                        best, best_step = v, step; best_state = {k: t.clone() for k, t in net.state_dict().items()}
                    if step - best_step >= a.patience or step == a.steps:
                        break
                b = torch.randint(0, ytr.shape[0], (64,), generator=g, device=DEV)
                loss = torch.sqrt(((forward(net, cfg, xtr, tr, b) - ytr[b]) ** 2).mean())
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            net.load_state_dict(best_state)
            torch.save(dict(state=best_state, head=a.head, run=run, feats=fe.state(), tr_stub=stub), os.path.join(HD, nm + ".pt"))
            V.jdump(dict(name=nm, head=a.head, run=run, h=h, best_step=best_step, val_rmse=best, minutes=(time.time() - t0) / 60), os.path.join(HD, nm + ".json"))
            print(f"[{nm}] val rmse {best:.4f} at step {best_step} | {(time.time() - t0) / 60:.1f} min", flush=True)
            del net, opt; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
