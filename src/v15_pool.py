"""v15: pools of stored head families, scored on VAL1k / VAL1k4 only (CPU, reads the stored *_val.npy predictions).

    python src/v15_pool.py --exp 2 --task T3 --fams E2_T3_R6k_base E2_T3_R6k_tok2 [--save T3_R6k_pool]
A family = all stored heads NAME_h*.  Printed: each family's ensemble, then the equal-weight pool of the families
(family means averaged; for seeds: wavelengths averaged, phases by circular mean of each family's read-out), and the
pool of all heads with equal weight per head.  Nothing here touches held-out data.
"""
import os, sys, glob, json, argparse, itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v14_common as W
import v15_common as U

TD = os.path.join(U.V15, "tasks"); PD = os.path.join(U.V15, "paper")


def heads(fam):
    f = sorted(glob.glob(os.path.join(TD, fam + "_h*_val.npy"))) or sorted(glob.glob(os.path.join(PD, fam + "_s*_val.npy")))
    return f


def score(E, task, y, va, readout=None):
    if task == "T4":
        return dict(T4=100 * float(np.sqrt(((y - va["spec"]) ** 2).mean(1)).mean()) * E.f1())
    if task == "T3":
        return dict(T3=100 * float(np.sqrt(((y.reshape(len(y), -1) - va["map"].reshape(len(y), -1)) ** 2).mean(1)).mean()))
    lam, dphi = y
    l, p = U.c1_seeds(E, lam, dphi, va["seeds"]); return dict(T5=l, T6=p)


def fam_pred(E, task, fam, va):
    ys = [np.load(f).astype(np.float32) for f in heads(fam)]
    assert ys, fam
    y = np.mean(ys, 0)
    if task != "T56":
        return y, len(ys), None
    best = None
    for mode in ("diff", "abs"):
        lam, dphi = W.seed_decode(y, E.ns, mode); s = score(E, task, (lam, dphi), va)
        if best is None or s["T6"] < best[1]["T6"]:
            best = ((lam, dphi), s, mode)
    return best[0], len(ys), best[2]


def pool(task, preds, w=None):
    w = np.ones(len(preds)) if w is None else np.asarray(w, dtype=np.float64); w = w / w.sum()
    if task != "T56":
        return sum(wi * p.astype(np.float64) for wi, p in zip(w, preds)).astype(np.float32)
    lam = sum(wi * p[0] for wi, p in zip(w, preds)); z = sum(wi * np.exp(1j * p[1]) for wi, p in zip(w, preds))
    return lam, np.angle(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--task", required=True); ap.add_argument("--fams", nargs="+", required=True)
    ap.add_argument("--subsets", type=int, default=0); ap.add_argument("--save", default=None)
    a = ap.parse_args()
    E = U.Exp(a.exp); va = E.labels("val", maps=a.task == "T3")
    P, out = {}, {}
    for fam in a.fams:
        y, n, ro = fam_pred(E, a.task, fam, va); P[fam] = y; s = score(E, a.task, y, va)
        out[fam] = dict(n=n, readout=ro, **s); print(f"{fam:40s} x{n} {ro or ''} {json.dumps({k: round(v, 3) for k, v in s.items()})}", flush=True)
    if len(a.fams) > 1:
        s = score(E, a.task, pool(a.task, [P[f] for f in a.fams]), va); out["POOL"] = s
        print(f"{'POOL (equal weight per family)':40s} {json.dumps({k: round(v, 3) for k, v in s.items()})}", flush=True)
        if a.subsets:
            for k in range(2, len(a.fams)):
                for sub in itertools.combinations(a.fams, k):
                    s = score(E, a.task, pool(a.task, [P[f] for f in sub]), va); out["POOL " + " + ".join(sub)] = s
                    print(f"  pool {' + '.join(x.split('_', 3)[-1] for x in sub):36s} {json.dumps({k_: round(v, 3) for k_, v in s.items()})}", flush=True)
    if a.save:
        os.makedirs(os.path.join(U.V15, "pools"), exist_ok=True); U.jdump(out, os.path.join(U.V15, "pools", a.save + ".json"))


if __name__ == "__main__":
    main()
