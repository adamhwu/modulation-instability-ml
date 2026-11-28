"""v4 FINAL: the only v4 code that reads test labels.  Scores every model once on the 200 test cases.

    python src/v4_final.py            (refuses to run twice; --force to override)
Physics models: 1,024 Monte Carlo shots (noise seed 2025), sigma models deterministic (+ 1,024-shot MC).
Writes results_v4/test_results.json and results_v4/test_predictions/<model>.npz.
"""
import os, sys, json, time, argparse, glob
import numpy as np
import torch

os.environ["MI_TEST_UNLOCK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4_common as C
from v4_common import V2, V3, V4, CK4, DEV
from data import Dataset

DRY = os.environ.get("MI_FINAL_DRYRUN") == "1"     # code test: val in place of test, 8 shots, 4 cases, scratch output
TSPLIT = "val" if DRY else "test"
SHOTS = 8 if DRY else 1024
NCASE = 4 if DRY else None
OUT = os.path.join(os.environ.get("MI_DRY_DIR", "."), "dry_test_results.json") if DRY else os.path.join(V4, "test_results.json")
PRED = os.path.join(os.environ.get("MI_DRY_DIR", "."), "dry_pred") if DRY else os.path.join(V4, "test_predictions")


def v2_mlp(name, te):
    from baselines import MLP, feats
    ck = torch.load(os.path.join(V2, "checkpoints", f"{name}_mlp.pt"), map_location=DEV, weights_only=False)
    x = feats(te["seeds"], ck["mu"].to(DEV), ck["sd"].to(DEV))
    ns = MLP(82).to(DEV); ns.load_state_dict(ck["nets"]["spec"]); nm = MLP(82 * 82).to(DEV); nm.load_state_dict(ck["nets"]["map"])
    with torch.no_grad():
        s = torch.nn.functional.softplus(ns(x)); m = torch.sigmoid(nm(x).view(-1, 82, 82)); m = 0.5 * (m + m.transpose(1, 2))
    return s.cpu().numpy(), m.cpu().numpy()


def p1_model(name, te):
    from v4_p1 import LLT, Paper, SymNet, make_x
    ck = torch.load(os.path.join(CK4, f"P1_{name}.pt"), map_location=DEV, weights_only=False)
    k, sym, use_idx, d_in = ck.get("k", 32), ck.get("sym", False), ck.get("use_idx", False), ck.get("d_in", 6)
    net = LLT(d_in=d_in, k=k) if ck["kind"] == "llt" else Paper(d_in=d_in)
    if sym:
        net = SymNet(net, d_in)
    net = net.to(DEV); net.load_state_dict(ck["state"]); net.eval()
    x = make_x(te["seeds"], te["idx"], ck["mu"].to(DEV), ck["sd"].to(DEV), sym, use_idx)
    with torch.no_grad():
        s, m = net(x)
    return s.cpu().numpy(), m.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); ap.add_argument("--only", default="")
    a = ap.parse_args()
    if os.path.exists(OUT) and not a.force and not a.only:
        print("test_results.json exists: final evaluation already done"); return
    os.makedirs(PRED, exist_ok=True)
    ds = Dataset()
    te = ds.torch_split(TSPLIT, DEV)
    tsp, tmp = ds.splits[TSPLIT]["spec"], ds.splits[TSPLIT]["map"]
    if NCASE:
        te = {k: v[:NCASE] for k, v in te.items()}; tsp, tmp = tsp[:NCASE], tmp[:NCASE]
    ref = C.ref_rmse(ds, TSPLIT)
    res = json.load(open(OUT)) if (a.only and os.path.exists(OUT)) else {}
    res["_ref_test"] = ref

    def score(name, ps, pm, extra=None):
        ps, pm = ps[:len(tsp)], pm[:len(tsp)]
        r = C.all_metrics(ps, pm, tsp, tmp, ref)
        if extra:
            r.update(extra)
        res[name] = r
        np.savez_compressed(os.path.join(PRED, name.replace("/", "__") + ".npz"), spec=ps, map=pm)
        print(f"{name:40s} spec {r['spec_rmse']:.4f} map {r['map_rmse']:.4f} | VRMSE {r['spec_vrmse']:.3f}/{r['map_vrmse']:.3f} "
              f"skill {r['spec_skill']:.3f}/{r['map_skill']:.3f} valid {r['map_valid_frac']:.2f}", flush=True)
        C.jdump(res, OUT)

    want = lambda n: (not a.only) or any(n.startswith(x) for x in a.only.split(","))
    tr = ds.splits["train"]
    if want("reference"):
        score("reference/train_mean", np.repeat(tr["spec"].mean(0)[None], len(tsp), 0), np.repeat(tr["map"].mean(0)[None], len(tsp), 0))
    # ---------------- v2 ----------------
    if want("v2"):
        for nm in ["ABC_s0", "ABC_s1", "ABC_s2", "LC_n3000"]:
            if not os.path.exists(os.path.join(V2, "checkpoints", f"{nm}_best.pt")):
                continue
            m, _ = C.load_abc(nm, ds)
            score(f"v2/{nm}", *C.mc_predict(m, te["seeds"], te["idx"], SHOTS, seed=2025, B=4))
            del m; torch.cuda.empty_cache()
        for nm in ["mlp_s0", "mlp_s1", "mlp_s2", "mlp_n3000_s0", "mlp_n3000_s1", "mlp_n3000_s2"]:
            score(f"v2/{nm}", *v2_mlp(nm, te))
    # ---------------- v3 ----------------
    if want("v3"):
        for nm in ["SIGMA", "SIGMA_3K", "SIGMA_PLUS", "MC65", "LNA"]:
            if not os.path.exists(os.path.join(V3, nm, "final.json")):
                continue
            m, sm, cfg = C.load_v3(nm, ds)
            if cfg["mode"] == "mc":
                score(f"v3/{nm}", *C.mc_predict(m, te["seeds"], te["idx"], SHOTS, seed=2025, B=4))
            else:
                score(f"v3/{nm}", *C.det_predict(sm, te["seeds"], te["idx"], B=8))
                score(f"v3/{nm}_mc1024", *C.mc_predict(m, te["seeds"], te["idx"], SHOTS, seed=2025, B=4))
            del m, sm; torch.cuda.empty_cache()
    # ---------------- v4 P1 (and P1 extras) ----------------
    if want("P1"):
        for d in sorted(glob.glob(os.path.join(V4, "P1", "*", "final.json"))):
            nm = os.path.basename(os.path.dirname(d))
            if os.path.exists(os.path.join(CK4, f"P1_{nm}.pt")):
                score(f"P1/{nm}", *p1_model(nm, te))
    # ---------------- v4 P2 ----------------
    if want("P2"):
        import v4_p2 as P2
        if not os.path.exists(P2.cache_path(TSPLIT)):
            P2.make_cache(TSPLIT)
        c = np.load(P2.cache_path(TSPLIT))
        from v4_p1 import llt_to_map
        if P2.K_FAC == 32:
            score("P2/physics_ABC_s0_1024", c["spec"], c["map"])
            score("P2/physics_rank32", c["spec"], llt_to_map(P2.factor(torch.tensor(c["map"], device=DEV))).cpu().numpy())
        built = {}
        for d in sorted(glob.glob(os.path.join(P2.OUT, "delta_*", "final.json"))):
            f = json.load(open(d)); nm = os.path.basename(os.path.dirname(d))
            if nm.endswith("_k82") != (P2.K_FAC == 82):      # full-rank extras are scored in a second pass with MI_P2_K=82
                continue
            if f["n_train"] not in built:
                built[f["n_train"]] = P2.build_inputs(ds, ["train", "val"] + (["test"] if TSPLIT == "test" else []), 300 if f["n_train"] == 300 else 2989)
            trd, vad, phys, X = built[f["n_train"]]
            ckp = torch.load(os.path.join(CK4, f"P2_{nm}.pt"), map_location=DEV, weights_only=False)
            net = P2.DeltaNet(X["train"].shape[1], phys, ckp.get("widths")).to(DEV)
            net.load_state_dict(ckp["state"])
            net.eval()
            with torch.no_grad():
                ps, pm = net(X[TSPLIT], TSPLIT)
            score(f"P2/{nm}", ps.cpu().numpy(), pm.cpu().numpy())
    # ---------------- v4 P3-P6 runs ----------------
    if want("runs"):
        import train_v4 as T4
        for d in sorted(glob.glob(os.path.join(V4, "runs", "*", "final.json"))):
            f = json.load(open(d)); nm = f["name"]; args = f["args"]
            bp = os.path.join(CK4, f"{nm}_best.pt")
            if not os.path.exists(bp):
                continue
            if "regrow" in args:                                             # P6 sigma runs
                import train_v4_sigma as T6
                from physics import PhysConfig
                cfgd = json.load(open(os.path.join(V4, "runs", nm, "config.json")))["cfg"]
                sd = torch.load(bp, map_location=DEV, weights_only=False)["model"]
                m = T4.MIModelV4(PhysConfig(**cfgd), ds.wl, "ABC", DEV, seed_corr=any(k.startswith("seed_pow") for k in sd))
                m.load_state_dict(sd)
                br = T6.Branching(m, regrow=[int(x) for x in args["regrow"].split(",") if x])
                score(f"runs/{nm}", *C.det_predict(br, te["seeds"], te["idx"], B=4))
                score(f"runs/{nm}_mc1024", *C.mc_predict(m, te["seeds"], te["idx"], SHOTS, seed=2025, B=4))
            else:
                ns = argparse.Namespace(**args)
                model, m, _, _ = T4.build_model(ns, ds)
                model.load_state_dict(torch.load(bp, map_location=DEV, weights_only=False)["model"])
                model.eval()
                score(f"runs/{nm}", *C.mc_predict(model, te["seeds"], te["idx"], SHOTS, seed=2025, B=4),
                      extra=dict(grad=f.get("grad"), chaos=f.get("chaos")))
            torch.cuda.empty_cache()
    res["_meta"] = dict(evaluated_at=C.now(), n_test=len(tsp), shots=SHOTS, noise_seed=2025, dry_run=DRY)
    C.jdump(res, OUT)


if __name__ == "__main__":
    main()
