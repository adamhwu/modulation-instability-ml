"""Priority-1 baselines.
(1) nominal physics, no training (only a closed-form global spectral scale).
(2) 5-layer MLP (seeds -> map, and a twin seeds -> spectrum), trained on the same 300 cases.
"""
import os, sys, json, time, math
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics import MIModel, PhysConfig
from data import Dataset
from train import evaluate, fit_scale, RES, DEV

torch.backends.cuda.matmul.allow_tf32 = False


def nominal(layers=154, name="nominal"):
    out = os.path.join(RES, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        return json.load(open(os.path.join(out, "final.json")))
    ds = Dataset()
    tr, va, te = (ds.torch_split(s, DEV) for s in ("train", "val", "test"))
    model = MIModel(PhysConfig(n_layers=layers), ds.wl, variant="A", device=DEV)
    fit_scale(model, tr)
    fv = evaluate(model, va, n_shots=1024, seed=2024, keep=True)
    ft = evaluate(model, te, n_shots=1024, seed=2025, keep=True)
    np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=fv.pop("pred_spec"),
                        val_map=fv.pop("pred_map"), test_spec=ft.pop("pred_spec"), test_map=ft.pop("pred_map"))
    final = dict(name=name, variant="nominal", val_spec_rmse=fv["spec_rmse"], val_map_rmse=fv["map_rmse"],
                 test_spec_rmse=ft["spec_rmse"], test_map_rmse=ft["map_rmse"],
                 val_per_case_spec=fv["spec_rmse_per_case"], val_per_case_map=fv["map_rmse_per_case"],
                 log_scale=float(model.log_scale), layers=layers)
    json.dump(final, open(os.path.join(out, "final.json"), "w"), indent=1)
    print(f"[{name}] VAL spec {fv['spec_rmse']:.4f} map {fv['map_rmse']:.4f} | TEST spec {ft['spec_rmse']:.4f} map {ft['map_rmse']:.4f}")
    return final


def mean_pred(name="mean_predictor"):
    """Reference: predict the training-set mean spectrum and mean map for every case."""
    out = os.path.join(RES, name)
    os.makedirs(out, exist_ok=True)
    ds = Dataset()
    tr, va, te = ds.splits["train"], ds.splits["val"], ds.splits["test"]
    ms, mm = tr["spec"].mean(0), tr["map"].mean(0)
    r = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()))
    pv = dict(val_spec=np.repeat(ms[None], len(va["spec"]), 0), val_map=np.repeat(mm[None], len(va["map"]), 0),
              test_spec=np.repeat(ms[None], len(te["spec"]), 0), test_map=np.repeat(mm[None], len(te["map"]), 0))
    np.savez_compressed(os.path.join(out, "predictions.npz"), **pv)
    final = dict(name=name, variant="reference", val_spec_rmse=r(pv["val_spec"], va["spec"]),
                 val_map_rmse=r(pv["val_map"], va["map"]), test_spec_rmse=r(pv["test_spec"], te["spec"]),
                 test_map_rmse=r(pv["test_map"], te["map"]),
                 val_per_case_spec=np.sqrt(((pv["val_spec"] - va["spec"]) ** 2).mean(1)).tolist(),
                 val_per_case_map=np.sqrt(((pv["val_map"] - va["map"]) ** 2).mean((1, 2))).tolist())
    json.dump(final, open(os.path.join(out, "final.json"), "w"), indent=1)
    print(f"[{name}] VAL spec {final['val_spec_rmse']:.4f} map {final['val_map_rmse']:.4f}")
    return final


def feats(seeds, mu, sd):
    lam = (seeds[:, :2] - mu) / sd
    ph = seeds[:, 2:4]
    return torch.cat([lam, torch.cos(ph), torch.sin(ph)], 1)


class MLP(nn.Module):
    """5 linear layers: 6 -> 256 -> 512 -> 1024 -> 2048 -> out."""

    def __init__(self, n_out, widths=(256, 512, 1024, 2048)):
        super().__init__()
        layers, d = [], 6
        for w in widths:
            layers += [nn.Linear(d, w), nn.ReLU()]
            d = w
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(Xtr, Ytr, Xva, Yva, kind, epochs=4000, lr=1e-3, wd=1e-5, bs=64, seed=0):
    torch.manual_seed(seed)
    P = Ytr.shape[1]
    n_out = P if kind == "spec" else P * P
    net = MLP(n_out).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def pred(X):
        y = net(X)
        if kind == "spec":
            return torch.nn.functional.softplus(y)
        m = torch.sigmoid(y.view(-1, P, P))
        return 0.5 * (m + m.transpose(1, 2))

    best, best_state, hist = 1e9, None, []
    n = Xtr.shape[0]
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = torch.sqrt(((pred(Xtr[b]) - Ytr[b]) ** 2).mean())
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep % 20 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                tr_l = torch.sqrt(((pred(Xtr) - Ytr) ** 2).mean()).item()
                va_l = torch.sqrt(((pred(Xva) - Yva) ** 2).mean()).item()
            hist.append(dict(epoch=ep, train=tr_l, val=va_l))
            if va_l < best:
                best, best_state = va_l, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return pred, hist, best, net


def mlp(name="mlp", n_train=None, epochs=4000, seed=0):
    """v2: seeded; the test split is NOT evaluated here (locked).  The selected networks are
    saved to checkpoints/ so final_eval.py can score test exactly once."""
    out = os.path.join(RES, name)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(RES, "checkpoints"), exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        return json.load(open(os.path.join(out, "final.json")))
    ds = Dataset()
    tr_name = ds.big_train(n_train) if n_train else "train"
    tr, va = ds.torch_split(tr_name, DEV), ds.torch_split("val", DEV)
    mu = tr["seeds"][:, :2].mean(0); sd = tr["seeds"][:, :2].std(0)
    X = {k: feats(s["seeds"], mu, sd) for k, s in (("tr", tr), ("va", va))}
    t0 = time.time()
    res = {}
    preds = {}
    nets = {}
    for kind, key in (("spec", "spec"), ("map", "map")):
        f, hist, best, net = train_mlp(X["tr"], tr[key], X["va"], va[key], kind, epochs=epochs, seed=seed)
        with torch.no_grad():
            pv = f(X["va"])
        res[kind] = dict(val=torch.sqrt(((pv - va[key]) ** 2).mean()).item(), hist=hist)
        dims = (1,) if kind == "spec" else (1, 2)
        res[kind]["val_per_case"] = torch.sqrt(((pv - va[key]) ** 2).mean(dims)).tolist()
        preds[f"val_{kind}"] = pv.cpu().numpy()
        nets[kind] = {k: v.cpu() for k, v in net.state_dict().items()}
    torch.save(dict(nets=nets, mu=mu.cpu(), sd=sd.cpu()), os.path.join(RES, "checkpoints", f"{name}_mlp.pt"))
    np.savez_compressed(os.path.join(out, "predictions.npz"), **preds)
    final = dict(name=name, variant="mlp", n_train=int(tr["seeds"].shape[0]), seed=seed, epochs=epochs,
                 val_spec_rmse=res["spec"]["val"], val_map_rmse=res["map"]["val"],
                 val_per_case_spec=res["spec"]["val_per_case"], val_per_case_map=res["map"]["val_per_case"],
                 hist_spec=res["spec"]["hist"], hist_map=res["map"]["hist"], minutes=(time.time() - t0) / 60,
                 test="locked: computed once by final_eval.py")
    json.dump(final, open(os.path.join(out, "final.json"), "w"), indent=1)
    print(f"[{name}] n_train={final['n_train']} seed={seed} VAL spec {final['val_spec_rmse']:.4f} "
          f"map {final['val_map_rmse']:.4f} | test locked")
    return final


def extra_train(ds, n):
    """Larger training set (disjoint from val/test) for a data-scaling reference."""
    import h5py
    from data import H5_PATH, _orient
    d = ds.raw
    excl = set(np.concatenate([d["val"], d["test"]]).tolist())
    rng = np.random.default_rng(99)
    cand = np.array([i for i in rng.permutation(ds.n_cases) if i not in excl])
    idx = np.sort(np.unique(np.concatenate([d["train"], cand[:max(0, n - len(d['train']))]])))[:n]
    with h5py.File(H5_PATH, "r") as f:
        dset = f["correlation/Correlation_Map"]          # (82, 82, 60000), case axis last
        maps = np.empty((len(idx), 82, 82), np.float32)
        for a in range(82):                              # contiguous slabs
            maps[:, :, a] = dset[a, :, :][:, idx].T
    return dict(idx=torch.tensor(idx, dtype=torch.float32, device=DEV),
                seeds=torch.tensor(d["seeds"][idx], dtype=torch.float32, device=DEV),
                spec=torch.tensor(d["spec"][idx] / ds.spec_norm, dtype=torch.float32, device=DEV),
                map=torch.tensor((maps + 1) / 2, dtype=torch.float32, device=DEV))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "mean"):
        mean_pred()
    if what in ("all", "nominal"):
        nominal()
    if what in ("all", "mlp"):
        mlp()
    if what == "mlp_seed":   # v2: python baselines.py mlp_seed <name> <seed> <n_train|0> <epochs>
        nm, sd_, n_, ep_ = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        mlp(name=nm, n_train=n_ or None, epochs=ep_, seed=sd_)
    if what == "mlp_big":
        if len(sys.argv) > 4 and sys.argv[4] == "cpu":
            DEV = "cpu"
            torch.set_num_threads(8)
        n = int(sys.argv[2])
        mlp(name=f"mlp_n{n}", n_train=n, epochs=int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
