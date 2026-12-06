"""v15 FINAL scoring: every frozen model and every same-budget baseline, ONCE, on P3k (2-seed), P3k4 (4-seed) and the
band set (2-seed tasks 1-2 only).  C1 per case (%), 1,000-resample bootstrap 95% intervals, paired differences vs the
same-budget baseline of the same cell.

    python src/v15_final.py --dry        (VAL1k / VAL1k4 only: code test, no held-out labels)
    python src/v15_final.py              (GPU queue job, the one held-out scoring)
The frozen list is results_v15/frozen.json (written BEFORE scoring, copied into NOTES): entries
  {id, exp, cells, role: best | runner | baseline | extra, budget, kind, spec, readout}
kind 'tasks'  : spec.names = stored v15_tasks networks, raw outputs averaged.
kind 'paper'  : spec.names = stored v15_paper networks, raw outputs averaged.
kind 'bridge' : spec = {tag, runs, heads, knn: optional k-NN config json}.
kind 'pool'   : spec.parts = list of {kind, names} whose decoded predictions are averaged with spec.weights.
For seed outputs the phase readout ('diff' or 'abs') is the entry's 'readout' (chosen on VAL1k at freeze time).
"""
import os, sys, time, json, argparse, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v14_common as W
import v15_common as U

FD = os.path.join(U.V15, "final")
FROZEN = os.path.join(U.V15, "frozen.json")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--frozen", default=FROZEN); a = ap.parse_args()
    assert a.dry or a.frozen == FROZEN
    if os.path.exists(os.path.join(FD, "DONE")) and not a.dry:
        print("FINAL already done: held-out sets are scored once"); return
    if not a.dry:
        os.environ["MI_TEST_UNLOCK"] = "1"
    import torch
    import v15_tasks as TK
    import v15_paper as PP
    import v15_bridge as BR
    import v15_knn as KN
    t0 = time.time()
    fz = json.load(open(a.frozen, encoding="utf-8"))
    E = {2: U.Exp(2), 4: U.Exp(4)}
    parts = {2: ["val"] if a.dry else ["P3k", "band"], 4: ["val"] if a.dry else ["P3k4"]}
    res, pcs, failed, preds = {}, {}, [], {}

    def raw_tasks(names, e, lab):
        return np.mean([TK.predict(nm, e, lab).astype(np.float32) for nm in names], 0)

    def raw_paper(names, e, kin, lab):
        X = PP.encode(e, kin, lab, "in").astype(np.float32); ys = []
        for nm in names:
            m, ck = PP.load(nm); ys.append(PP.RB.predict(m, X)); del m; torch.cuda.empty_cache()
        return np.mean(ys, 0)

    def predict(ent, e, part, lab):
        """-> dict cell -> decoded prediction (spec (n,82) / map (n,82,82) / (lam, dphi))."""
        kind, sp = ent["kind"], ent["spec"]
        if kind == "bridge":
            ps, pm = BR.predict(e, sp["tag"], sp.get("budget", ent["budget"]), sp["runs"], sp["heads"], split=part)
            if sp.get("knn"):
                ps, pm = KN.apply(e, os.path.join(U.V15, sp["knn"]), lab["seeds"], ps, pm)
            return dict(T1=ps, T2=pm)
        if kind in ("tasks", "paper"):
            task = sp["task"]; kin, kout = PP.SPEC[task]
            if kind == "tasks":
                y = raw_tasks(sp["names"], e, lab)
                if kout == "seeds":
                    return dict(T56=W.seed_decode(y, e.ns, ent.get("readout", "diff")))
                return {task: y}
            y = raw_paper(sp["names"], e, kin, lab)
            if kout == "seeds":
                return dict(T56=PP.decode(e, "seeds", y, ent.get("readout", "diff")))
            return {task: PP.decode(e, kout, y)}
        if kind == "pool":
            outs = [predict(dict(ent, kind=p["kind"], spec=p), e, part, lab) for p in sp["parts"]]
            w = np.asarray(sp.get("weights") or [1.0] * len(outs), dtype=np.float64); w = w / w.sum(); r = {}
            for k in outs[0]:
                if k == "T56":                                             # circular mean of phases, mean of wavelengths
                    lam = sum(wi * o[k][0] for wi, o in zip(w, outs))
                    z = sum(wi * np.exp(1j * o[k][1]) for wi, o in zip(w, outs)); r[k] = (lam, np.angle(z))
                else:
                    r[k] = sum(wi * np.asarray(o[k], dtype=np.float64) for wi, o in zip(w, outs)).astype(np.float32)
            return r
        raise KeyError(kind)

    def put(ent, cell, part, pc):
        key = f"{ent['id']}|{cell}|{part}"
        c1 = np.asarray(pc["C1"])
        r = dict(id=ent["id"], exp=ent["exp"], cell=cell, part=part, role=ent["role"], budget=ent["budget"], C1=100 * float(c1.mean()),
                 ci=[100 * x for x in W.boot(c1)], n=int(len(c1)))
        for k in ("PMabs", "DEGabs"):
            if k in pc:
                r[k] = float(np.mean(pc[k]))
        res[key] = r; pcs[key] = c1
        print(f"{key}: C1 {r['C1']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]", flush=True)

    labs = {}
    for ent in fz["entries"]:
        e = E[ent["exp"]]
        for part in parts[ent["exp"]]:
            if part == "band" and not set(ent["cells"]) <= {"T1", "T2"}:
                continue
            try:
                if (ent["exp"], part) not in labs:
                    labs[ent["exp"], part] = e.labels(part)
                lab = labs[ent["exp"], part]
                out = predict(ent, e, part, lab)
                for cell in ent["cells"]:
                    if cell == "T1":
                        put(ent, cell, part, V.pc_spec(e.D, out["T1"], lab["spec"]))
                    elif cell == "T4":
                        put(ent, cell, part, V.pc_spec(e.D, out["T4"], lab["spec"]))
                    elif cell in ("T2", "T3"):
                        put(ent, cell, part, V.pc_map(e.D, out[cell], lab["map"]))
                        if ent["role"] in ("best",) and part in ("P3k", "P3k4") and not a.dry:
                            preds[f"{ent['id']}|{cell}"] = np.asarray(out[cell][:4], dtype=np.float32)       # example maps for the plots
                    else:
                        lam, dphi = out["T56"]
                        L, P = W.pc_seeds(lam, dphi, W.lam_true(e.K, lab["seeds"], e.ns), W.dphi_true(lab["seeds"], e.ns), e.K["lam_max"] - e.K["lam_min"])
                        put(ent, cell, part, L if cell == "T5" else P)
            except Exception:
                failed.append(f"{ent['id']}|{part}"); traceback.print_exc()
            torch.cuda.empty_cache()
    # paired differences vs the same-budget baseline of the same cell
    paired = {}
    for key, r in res.items():
        if r["role"] == "baseline":
            continue
        bk = [k for k, b in res.items() if b["role"] == "baseline" and b["exp"] == r["exp"] and b["cell"] == r["cell"] and b["part"] == r["part"] and b["budget"] == r["budget"]]
        for k in bk:
            paired[f"{key} - {k.split('|')[0]}"] = {kk: 100 * v for kk, v in W.pboot(pcs[key], pcs[k]).items()}
    out = dict(dry=a.dry, minutes=(time.time() - t0) / 60, failed=failed, results=res, paired=paired, paper={2: W.PAPER2, 4: W.PAPER4},
               time=time.strftime("%Y-%m-%d %H:%M:%S"), frozen=fz)
    os.makedirs(FD, exist_ok=True)
    U.jdump(out, os.path.join(FD, "final_dry.json" if a.dry else "final.json"))
    if not a.dry:
        np.savez_compressed(os.path.join(FD, "percase_C1.npz"), **{k.replace("|", "__"): v for k, v in pcs.items()})
        ex = {k.replace("|", "__"): v for k, v in preds.items()}
        for exp, part in ((2, "P3k"), (4, "P3k4")):
            if (exp, part) in labs:
                ex[f"true_map_{part}"] = labs[exp, part]["map"][:4]; ex[f"true_seeds_{part}"] = labs[exp, part]["seeds"][:4]
        np.savez_compressed(os.path.join(FD, "example_maps.npz"), **ex)
        open(os.path.join(FD, "DONE"), "w", encoding="utf-8").write(out["time"])
    print(f"final {'(dry) ' if a.dry else ''}done in {out['minutes']:.1f} min; failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
