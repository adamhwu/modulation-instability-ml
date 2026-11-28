"""v9 goal 2: physics stages in order, each from the last KEPT state, trace shift always on.

    python src/v9_chain.py
Carry-forward rule (brief): keep a stage only if it improves val map skill by >= 0.005 without worsening
val spectrum RMSE by more than 0.002 (70 non-band val cases, 1,024 shots, best-on-val state).
State in results_v9/chain.json; resumable (finished stages are skipped, a running stage resumes from its
checkpoint).  After the chain: seeds 1 and 2 of the final configuration (all kept options at once, from J_s0).
"""
import os, sys, json, time, subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v9_common import V9, V7, ROOT

STAGES = [("S1", ["branch"], "WS", 3000, "branch unfrozen + spectrum-slope loss"),
          ("S2", ["sinc", "ase1"], None, 4000, "paper inputs: sinc pulses, ASE on the seed side only"),
          ("S3", ["det"], None, 3000, "richer detector: learned response + uniform shift component"),
          ("S4", ["reg"], None, 3000, "targets registered (each acquisition's offset removed)"),
          ("S5", ["drift"], None, 3000, "finer drift (96-knot pump-power and gain splines)")]
CH = os.path.join(V9, "chain.json")


def val_of(run):
    m = json.load(open(os.path.join(V7, "runs", run, "final.json"), encoding="utf-8"))["val_nb"]
    return dict(map_skill=m["map_skill"], spec_rmse=m["spec_rmse"], map_rmse=m["map_rmse"])


def train(name, init, loss, opts, steps, seed=0):
    if os.path.exists(os.path.join(V7, "runs", name, "final.json")):
        return
    cmd = [sys.executable, os.path.join(ROOT, "src", "train_v7.py"), "--name", name, "--arm", "V9", "--init", init, "--loss-arm", loss, "--steps", str(steps), "--seed", str(seed)]
    if opts:
        cmd += ["--opts", ",".join(opts)]
    print(time.strftime("%H:%M:%S"), "RUN", " ".join(cmd[2:]), flush=True)
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc != 0:
        raise SystemExit(f"{name} failed rc={rc}")


def main():
    st = json.load(open(CH, encoding="utf-8")) if os.path.exists(CH) else dict(base="J_s0", opts=[], loss="W", log=[], done=[])
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for tag, opts, loss, steps, desc in STAGES:
        if tag in st["done"] or (only and tag not in only):
            continue
        name = f"{tag}_s0"
        train(name, st["base"], loss or st["loss"], st["opts"] + opts, steps)
        b, n = val_of(st["base"]), val_of(name)
        gain, dspec = n["map_skill"] - b["map_skill"], n["spec_rmse"] - b["spec_rmse"]
        keep = gain >= 0.005 and dspec <= 0.002
        rec = dict(stage=tag, what=desc, run=name, base=st["base"], base_val=b, val=n, gain_map_skill=gain, d_spec_rmse=dspec, kept=bool(keep), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        st["log"].append(rec); st["done"].append(tag)
        if keep:
            st["base"], st["opts"], st["loss"] = name, st["opts"] + opts, loss or st["loss"]
        json.dump(st, open(CH, "w", encoding="utf-8"), indent=1)
        print(f"{time.strftime('%H:%M:%S')} DECISION {tag} ({desc}): val map skill {b['map_skill']:+.4f} -> {n['map_skill']:+.4f} ({gain:+.4f}), spec {b['spec_rmse']:.4f} -> {n['spec_rmse']:.4f} ({dspec:+.4f}) "
              f"=> {'KEPT' if keep else 'not kept'}; base now {st['base']} opts {st['opts']} loss {st['loss']}", flush=True)
    if "--seeds" in sys.argv and "seeds" not in st["done"]:
        steps = 4000 if "sinc" in st["opts"] else 3000
        for s in (1, 2):
            train(f"V9F_s{s}", "J_s0", st["loss"], st["opts"], steps, seed=s)
        st["done"].append("seeds"); json.dump(st, open(CH, "w", encoding="utf-8"), indent=1)
    print("chain done; final base", st["base"], st["opts"], st["loss"], flush=True)


if __name__ == "__main__":
    main()
