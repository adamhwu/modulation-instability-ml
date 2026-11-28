"""v10 decisions between stages (val only).  Writes results_v10/decisions.json and the next queue jobs.

    python src/v10_decide.py knee     # N_knee, regional knees -> S1a / S1b / S1d placement and gate bias
    python src/v10_decide.py s1       # best of S1a / b / c / d -> S2 arms (D1, D2) on top of it
    python src/v10_decide.py s2       # D1 / D2 pass rule (+0.005 val map skill, spectrum within +0.002)
"""
import os, sys, json, glob, math, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v5_common import ROOT

V10 = os.path.join(ROOT, "results_v10"); RUNS = os.path.join(V10, "runs"); Q = os.path.join(V10, "queue")
DEC = os.path.join(V10, "decisions.json")
ZS = 134.75; L = 385.0


def val(name):
    for base in (RUNS, os.path.join(ROOT, "results_v7", "runs")):
        f = os.path.join(base, name, "final.json")
        if os.path.exists(f):
            v = json.load(open(f, encoding="utf-8"))["val_nb"]
            return dict(map_skill=v["map_skill"], spec_rmse=v["spec_rmse"], map_rmse=v["map_rmse"])
    return None


def nlay(name):
    return sum(json.load(open(os.path.join(RUNS, name, "final.json"), encoding="utf-8"))["n_layers"])


def queue(n, cmd):
    open(os.path.join(Q, n + ".cmd"), "w", encoding="utf-8").write(cmd + "\n")


def main():
    what = sys.argv[1]
    dec = json.load(open(DEC, encoding="utf-8")) if os.path.exists(DEC) else {}
    if what == "knee":
        ref = val("K20")["map_skill"]
        Ns = [2, 4, 6, 8, 12, 16]
        good = [N for N in Ns if val(f"K{N:02d}") and val(f"K{N:02d}")["map_skill"] >= ref - 0.005]
        nk = min(good) if good else 20
        rf = val("RF")
        reg = {}
        for side, names, region in (("low", ["RL1", "RL3", "RL9"], ZS), ("high", ["RH3", "RH9", "RH27"], L - ZS)):
            ok = [(n, int(n[2:])) for n in names if val(n)]
            g = [k for n, k in ok if val(n)["map_skill"] >= rf["map_skill"] - 0.005] if rf else []
            kn = min(g) if g else None
            reg[side] = dict(knee_layers=kn, knee_step_m=(region / kn) if kn else None, finest_tested_step_m=region / max(k for _, k in ok) if ok else None,
                             skills={n: val(n)["map_skill"] for n, _ in ok})
        # where does the fine route start open: the region whose own sweep gains more from its coarsest to its finest setting
        # (not the comparison with RF: RF has one extra branch layer at 130-135 m that none of the low-region runs has)
        gain = {}
        for side_, names in (("low", ["RL1", "RL3", "RL9"]), ("high", ["RH3", "RH9", "RH27"])):
            ok = [n for n in names if val(n)]
            gain[side_] = (val(ok[-1])["map_skill"] - val(ok[0])["map_skill"]) if len(ok) >= 2 else 0.0
            reg[side_]["sweep_gain"] = gain[side_]
        side = "late" if gain["high"] > gain["low"] else "early"
        ratio = abs(gain["high"] - gain["low"])
        bias = ratio >= 0.005
        Kc = max(2, round(nk / 3)); m = max(2, round(2 * nk / Kc))
        opts = [1, 2, 4] if 4 * Kc >= nk else [1, max(2, m // 2), m]
        dec["knee"] = dict(N_knee=nk, K20_skill=ref, within=good, regional=reg, open_side=side if bias else None, step_ratio=ratio,
                           placement=dict(coarse=Kc, fine_per_segment=m, fine_total=Kc * m, adapt_opts=opts), time=time.strftime("%H:%M:%S"))
        gb = f" --gate-init-high 0.5 --gate-split {ZS} --gate-high-side {side}" if bias else ""
        queue("050_S1a", f"python src/train_v10.py --name S1a --mode cfr --coarse {Kc} --fine {m} --gates free{gb} --steps 4000")
        queue("051_S1b", f"python src/train_v10.py --name S1b --mode cfr --coarse {Kc} --fine {m} --gates surprise --steps 4000")
        queue("052_S1d", f"python src/train_v10.py --name S1d --mode adapt --coarse {Kc} --adopts {','.join(map(str, opts))} --steps 4000")
        queue("053_decide_s1", "python src/v10_decide.py s1")
    elif what == "s1":
        c = {n: val(n) for n in ("S1a", "S1b", "S1d") if val(n)}
        if val("V10_S1c"):
            c["S1c"] = val("V10_S1c")
        best = max(c, key=lambda n: c[n]["map_skill"])
        v10c = [n for n in c if n != "S1c"]
        dec["s1"] = dict(val=c, best=best, best_v10=max(v10c, key=lambda n: c[n]["map_skill"]) if v10c else None, time=time.strftime("%H:%M:%S"))
        if best != "S1c":
            queue("070_A1", f"python src/train_v10.py --name A1 --from-run {best} --pool2 --steps 3000")
        if best == "S1c":
            base = "--mode pool --init V10_S1c --shots 256"
        else:
            base = f"--from-run {best}"
        queue("060_S2_D1", f"python src/train_v10.py --name S2_D1 {base} --detbranch --steps 3000")
        queue("061_S2_D2", f"python src/train_v10.py --name S2_D2 {base} --latent --steps 3000")
        queue("062_S2_ctl", f"python src/train_v10.py --name S2_ctl {base} --steps 3000")
        queue("063_decide_s2", "python src/v10_decide.py s2")
    elif what == "s2":
        ctl = val("S2_ctl")
        out = {}
        for n in ("S2_D1", "S2_D2"):
            v = val(n)
            if v and ctl:
                out[n] = dict(val=v, gain=v["map_skill"] - ctl["map_skill"], d_spec=v["spec_rmse"] - ctl["spec_rmse"],
                              passed=bool(v["map_skill"] - ctl["map_skill"] >= 0.005 and v["spec_rmse"] - ctl["spec_rmse"] <= 0.002))
        dec["s2"] = dict(control=ctl, arms=out, time=time.strftime("%H:%M:%S"))
    elif what == "s3":                                                                    # S3: best of S1 / S2.5 (+ passing D arms), 2 seeds x 6,000 steps from J_s0
        rule = lambda v, c: v and c and (v["map_skill"] - c["map_skill"] >= 0.005) and (v["spec_rmse"] - c["spec_rmse"] <= 0.002)
        s1a_cfg = "--mode cfr --coarse {c} --fine {m} --gates free --gate-init-high 0.5 --gate-split 134.75 --gate-high-side late".format(c=dec["knee"]["placement"]["coarse"], m=dec["knee"]["placement"]["fine_per_segment"])
        cands = {"S1a": (val("S1a"), s1a_cfg)}
        att = {}
        a1, a2, a3r, a3u, ctl = val("A1"), val("A2"), val("A3_reg"), val("A3_uni"), val("S2_ctl")
        att["A1"] = dict(val=a1, control="S2_ctl", control_val=ctl, passed=bool(rule(a1, ctl)))
        att["A2"] = dict(val=a2, control="S1a", control_val=val("S1a"), passed=bool(rule(a2, val("S1a"))))
        att["A3"] = dict(val=a3r, control="A3_uni", control_val=a3u, passed=bool(rule(a3r, a3u)))
        if att["A2"]["passed"]:
            cands["A2"] = (a2, "--mode cfr --coarse {c} --fine {m} --gates free --gate-init 0.9 --mu 0.03 --mu-anneal 0.5".format(c=dec["knee"]["placement"]["coarse"], m=dec["knee"]["placement"]["fine_per_segment"]))
        if att["A3"]["passed"]:
            cands["A3_reg"] = (a3r, "--mode single --zb regional:134.75:2:22")
        best = max(cands, key=lambda n: cands[n][0]["map_skill"])
        cfg = cands[best][1]
        if att["A1"]["passed"] and "cfr" in cfg:
            cfg += " --pool2"
        dpass = [k for k, v in dec.get("s2", {}).get("arms", {}).items() if v.get("passed")]
        if "S2_D1" in dpass:
            cfg += " --detbranch"
        if "S2_D2" in dpass:
            cfg += " --latent"
        dec["s3"] = dict(attempts=att, candidates={k: v[0] for k, v in cands.items()}, chosen=best, config=cfg, d_passed=dpass, time=time.strftime("%H:%M:%S"))
        for sd in (0, 1):
            queue(f"08{sd}_S3_s{sd}", f"python src/train_v10.py --name S3_s{sd} {cfg} --steps 6000 --seed {sd}")
        queue("085_decide_b", "python src/v10_decide.py b S3_s0")
    elif what == "final":                                                                 # model list for the single final scoring
        R = lambda n: os.path.exists(os.path.join(RUNS, n, "final.json"))
        ks = [n for n in ("K02", "K04", "K06", "K08", "K12", "K16", "K20", "K39") if R(n)]
        best_k = max(ks, key=lambda n: val(n)["map_skill"])
        rg = [n for n in ("RF", "RL1", "RL3", "RL9", "RH3", "RH9", "RH27") if R(n)]
        best_r = max(rg, key=lambda n: val(n)["map_skill"])
        nk = "K%02d" % dec["knee"]["N_knee"]
        v10 = []
        for n in [nk, best_k, best_r, "S1a", "S1b", "S1d", "S2_D1", "S2_D2", "S2_ctl", "A1", "A2", "A3_reg", "A3_uni", "S3_s0", "S3_s1", "B", "D_ens"]:
            if R(n) and n not in v10:
                v10.append(n)
        heads = [f"sum_seeds__W_s0__h{i}" for i in range(8)] + [f"sum_seeds__L1_s0__h{i}" for i in range(8)]
        cfg = dict(v10=v10, v7=["V10_S1c", "L1_s0"], bridges={"v9_bridge_16heads": heads}, S1c="V10_S1c", B="B" if R("B") else None,
                   v7_extra={"V10_S1c": dict(params=6646049, sec_per_step=0.36)})
        json.dump(cfg, open(os.path.join(V10, "final_models.json"), "w", encoding="utf-8"), indent=1)
        dec["final_models"] = cfg
    elif what == "b":                                                                     # S4: single route at 2 x N_knee, branch widened to the S3 model's parameter count
        import v5_common as C
        import v10_model as M
        D = C.V5Data()
        s3 = sys.argv[2]
        target = json.load(open(os.path.join(RUNS, s3, "final.json"), encoding="utf-8"))["params"]
        N = 2 * dec["knee"]["N_knee"]
        sp = lambda w: dict(mode="single", zb=M.uniform(0.385, N).tolist(), width_mult=w)
        p1 = M.build(D, sp(1.0)).n_params(); p2 = M.build(D, sp(2.0)).n_params()
        w = 1.0 + (target - p1) / max(p2 - p1, 1)
        w = max(w, 1.0)
        pw = M.build(D, sp(w)).n_params()
        dec["b"] = dict(target_params=target, N=N, width_mult=w, params=pw, rel_diff=(pw - target) / target, time=time.strftime("%H:%M:%S"))
        queue("090_B", f"python src/train_v10.py --name B --mode single --zb uniform:{N} --width {w:.4f} --steps 4000")
    json.dump(dec, open(DEC, "w", encoding="utf-8"), indent=1)
    print(json.dumps(dec.get(what if what != "knee" else "knee"), indent=1)[:3000], flush=True)


if __name__ == "__main__":
    main()
