"""v14 final scoring (clean track).  Scores every v14 model ONCE on P3k (2-seed), the band set (2-seed, secondary) and
P3k4 (4-seed); C1 per case, averaged (%), phase / 360 deg; bootstrap 95% intervals; paired differences vs the
data-matched paper network (same exp and task).

    python src/v14_final.py --dry        (val sets only: code test, no held-out labels)
    python src/v14_final.py              (GPU queue job, the one held-out scoring)
Ensembles = mean of the raw outputs of every stored network of a family (decided before scoring).  For seed outputs
the phase-difference readout ('diff' or 'abs', v14_common.seed_decode) is chosen per family on val.
"""
import os, sys, time, json, glob, argparse, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v14_common as W

FD = os.path.join(W.V14, "final"); os.makedirs(FD, exist_ok=True)


def fams(d, prefix):
    """{family: [names]} of stored networks, family = name without the _h<k> / _s<k> suffix."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, prefix + "*.json"))):
        nm = os.path.basename(f)[:-5]
        if "_h9" in nm or "_s9" in nm:                                  # smoke tests
            continue
        out.setdefault(nm.rsplit("_", 1)[0], []).append(nm)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    if not a.dry:
        os.environ["MI_TEST_UNLOCK"] = "1"
    import torch
    import v14_tasks as TK
    import v14_paper as PP
    import v14_bridge as BR
    t0 = time.time()
    res, pcs, failed = {}, {}, []
    E2, E4 = TK.Exp(2), TK.Exp(4)
    parts2 = ["val"] if a.dry else ["P3k", "band"]
    parts4 = ["val"] if a.dry else ["P3k4"]
    phys_split = dict(val="val_nb", P3k="P3k", band="band")
    labs = {("2", p): E2.labels(p) for p in parts2}
    labs.update({("4", p): E4.labels(p) for p in parts4})
    labs_val = {"2": E2.labels("val"), "4": E4.labels("val")}

    def put(exp, task, model, part, pc, extra=None):
        key = f"E{exp}|{task}|{model}|{part}"
        c1 = 100 * np.asarray(pc["C1"])
        r = dict(C1=float(c1.mean()), ci=[100 * x for x in W.boot(pc["C1"])], n=int(len(c1)))
        for k, v in pc.items():
            if k != "C1":
                r[k] = float(np.sqrt(np.mean(v))) if k == "C0" else float(np.mean(v))
        if extra:
            r.update(extra)
        res[key] = r; pcs[key] = np.asarray(pc["C1"])
        print(f"{key}: C1 {r['C1']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]", flush=True)

    def score(E, task, kout, pred, lab, exp, model, part, mode=None, extra=None):
        if kout == "spec":
            put(exp, task, model, part, V.pc_spec(E.D, pred, lab["spec"]), extra)
        elif kout == "map":
            put(exp, task, model, part, V.pc_map(E.D, pred, lab["map"]), extra)
        else:
            lam, dphi = pred
            L, P = W.pc_seeds(lam, dphi, W.lam_true(E.K, lab["seeds"], E.ns), W.dphi_true(lab["seeds"], E.ns), E.K["lam_max"] - E.K["lam_min"])
            put(exp, "T5", model, part, L, extra); put(exp, "T6", model, part, P, dict(extra or {}, readout=mode))

    def safe(label, fn):
        try:
            fn()
        except Exception:
            failed.append(label); traceback.print_exc()

    def pick_mode(E, yval, labv, dec):
        best = None
        for mode in ("diff", "abs"):
            lam, dphi = dec(yval, mode)
            _, P = W.pc_seeds(lam, dphi, W.lam_true(E.K, labv["seeds"], E.ns), W.dphi_true(labv["seeds"], E.ns), 5.0)
            v = float(P["C1"].mean())
            if best is None or v < best[1]:
                best = (mode, v)
        return best[0]

    # ---------------------------------------------------------------- 2-seed tasks 1-2: clean bridge + clean physics
    def bridge():
        for p in parts2:
            ps, pm = BR.predict(phys_split[p])
            score(E2, "T1", "spec", ps, labs["2", p], 2, "BRc", p); score(E2, "T2", "map", pm, labs["2", p], 2, "BRc", p)
            c = W.load_phys("L1_s0", phys_split[p])
            score(E2, "T1", "spec", c["spec"], labs["2", p], 2, "L1c_phys", p); score(E2, "T2", "map", c["map"].astype(np.float32), labs["2", p], 2, "L1c_phys", p)
    safe("bridge", bridge)

    # ---------------------------------------------------------------- task heads (ours) and paper networks
    def family(E, exp, fam, names, kind):
        task = names[0].split("_")[1]
        kin, kout = TK.SPEC[task]
        if kind == "head":
            pv = lambda nm, lab: TK.predict(nm, E, lab)
            yval = np.mean([np.load(os.path.join(TK.TD, nm + "_val.npy")) for nm in names], 0)
            dec = lambda y, mode: W.seed_decode(y, E.ns, mode)
        else:
            def pv(nm, lab):
                m, ck = PP.load(nm)
                return PP.RB.predict(m, PP.encode(E, kin, lab, "in").astype(np.float32))
            yval = np.mean([np.load(os.path.join(PP.PD, nm + "_val.npy")) for nm in names], 0)
            dec = lambda y, mode: PP.decode(E, "seeds", y, mode)
        mode = pick_mode(E, yval, labs_val[str(exp)], dec) if kout == "seeds" else None
        parts = parts2 if exp == 2 else parts4
        for p in parts:
            lab = labs[str(exp), p]
            ys = [pv(nm, lab) for nm in names]
            for tag, y in [(f"{fam}_ens{len(names)}", np.mean(ys, 0))] + [(nm, y) for nm, y in zip(names, ys)]:
                if kout == "seeds":
                    pred = dec(y, mode)
                elif kind == "paper":
                    pred = PP.decode(E, kout, y)
                else:
                    pred = y
                score(E, task, kout, pred, lab, exp, tag, p, mode)

    for exp, E in ((2, E2), (4, E4)):
        for fam, names in fams(TK.TD, f"E{exp}_").items():
            safe(fam, lambda: family(E, exp, fam, names, "head"))
        for fam, names in fams(PP.PD, f"P{exp}_").items():
            safe(fam, lambda: family(E, exp, fam, names, "paper"))

    # ---------------------------------------------------------------- paired differences vs the data-matched paper network
    paired = {}
    def pairs():
        for key in list(res):
            e, t, m, p = key.split("|")
            if "_ens" not in m or m.startswith("P"):
                continue
            pk = [k for k in res if k.startswith(f"{e}|{t}|P{e[1]}_") and "_ens" in k and k.endswith("|" + p)]
            for k in pk:
                paired[f"{key} - {k.split('|')[2]}"] = {kk: 100 * v for kk, v in W.pboot(pcs[key], pcs[k]).items()}
        for p in parts2:                                                  # bridge vs paper networks
            for t in ("T1", "T2"):
                k1 = f"E2|{t}|BRc|{p}"
                for k in [k for k in res if k.startswith(f"E2|{t}|P2_") and "_ens" in k and k.endswith("|" + p)]:
                    paired[f"{k1} - {k.split('|')[2]}"] = {kk: 100 * v for kk, v in W.pboot(pcs[k1], pcs[k]).items()}
    safe("paired", pairs)
    out = dict(dry=a.dry, minutes=(time.time() - t0) / 60, failed=failed, results=res, paired=paired, paper2=W.PAPER2, paper4=W.PAPER4,
               time=time.strftime("%Y-%m-%d %H:%M:%S"))
    W.jdump(out, os.path.join(FD, "final_dry.json" if a.dry else "final.json"))
    if not a.dry:
        np.savez_compressed(os.path.join(FD, "percase_C1.npz"), **{k.replace("|", "__"): v for k, v in pcs.items()})
        open(os.path.join(FD, "DONE"), "w", encoding="utf-8").write(out["time"])
    print(f"final {'(dry) ' if a.dry else ''}done in {out['minutes']:.1f} min; failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
