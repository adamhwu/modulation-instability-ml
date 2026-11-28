"""v9 steps that depend on the outcome of the physics chain (results_v9/chain.json).

    python src/v9_post.py heads      # cache the final physics model, 8 + 8 bridge heads on it (without / with index input)
    python src/v9_post.py seeds 1    # seed 1 (2, ...) of the final physics configuration, trained from J_s0 for the same total steps
    python src/v9_post.py t6k        # OPTIONAL 10% data: the final physics configuration trained on 5,970 cases (from J_s0)
    python src/v9_post.py heads6k    # OPTIONAL 10% data: bridge heads on W_s0 trained on the same 5,970 cases
    python src/v9_post.py precache   # label-free test/band predictions of every physics run listed for the final
Final physics model = the best val map skill among the chain's last kept state and the control continuation(s)
(S1c_s0, ...: the same options trained longer with no further change), written to results_v9/final_base.json.
"""
import os, sys, json, subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v9_common as C9
from v9_common import V9, V7, ROOT

PY = sys.executable
CONTROLS = ["S1c_s0", "L1_s0"]


def run(args):
    print("RUN", " ".join(args), flush=True)
    rc = subprocess.call([PY] + args, cwd=ROOT)
    if rc != 0:
        raise SystemExit(f"failed rc={rc}: {args}")


def fj(name):
    return json.load(open(os.path.join(V7, "runs", name, "final.json"), encoding="utf-8"))


def config_of(name):
    """Options, loss and total training steps since J_s0 of a v9 run (following its init chain)."""
    f = fj(name); steps, n = 0, name
    while n and n != "J_s0":
        g = fj(n); steps += int(g["steps"]); n = g["args"].get("init")
    return dict(opts=f["args"].get("opts", []), loss=f["args"]["loss_arm"], steps=steps)


def final_base():
    p = os.path.join(V9, "final_base.json")
    ch = json.load(open(os.path.join(V9, "chain.json"), encoding="utf-8"))
    cands = [ch["base"]] + [c for c in CONTROLS if os.path.exists(os.path.join(V7, "runs", c, "final.json"))]
    val = {c: fj(c)["val_nb"] for c in cands}
    best = max(cands, key=lambda c: val[c]["map_skill"])
    rec = dict(base=best, candidates={c: dict(map_skill=val[c]["map_skill"], spec_rmse=val[c]["spec_rmse"], map_rmse=val[c]["map_rmse"]) for c in cands}, **config_of(best))
    json.dump(rec, open(p, "w", encoding="utf-8"), indent=1)
    print("final physics model:", json.dumps(rec), flush=True)
    return rec


def main():
    what = sys.argv[1]
    if what == "heads":
        fb = final_base()
        C9.cache_run(fb["base"], C9.add_train6k(C.V5Data()))
        for dr in ([], ["--drift"]):
            run(["src/v9_bridge.py", "--run", fb["base"], "--variant", "sum_seeds", "--seeds"] + [str(s) for s in range(8)] + dr)
    elif what == "seeds":
        fb = final_base()
        for s in sys.argv[2:]:
            a = ["src/train_v7.py", "--name", f"V9F_s{s}", "--arm", "V9", "--init", "J_s0", "--loss-arm", fb["loss"], "--steps", str(min(fb["steps"], 8000)), "--seed", s]
            run(a + (["--opts", ",".join(fb["opts"])] if fb["opts"] else []))
    elif what in ("long", "t6k"):                            # chain's last kept state + 4,000 steps: on the 2,989 cases (L1) or on 5,970 cases (T6K)
        ch = json.load(open(os.path.join(V9, "chain.json"), encoding="utf-8"))
        a = ["src/train_v7.py", "--name", "L1_s0" if what == "long" else "T6K_s0", "--arm", "V9", "--init", ch["base"], "--loss-arm", ch["loss"], "--steps", "4000"]
        a += ["--train-set", "train6k"] if what == "t6k" else []
        run(a + (["--opts", ",".join(ch["opts"])] if ch["opts"] else []))
    elif what == "heads6k":
        C9.cache_run("W_s0", C9.add_train6k(C.V5Data()), splits=("train6k",))
        for dr in ([], ["--drift"]):
            run(["src/v9_bridge.py", "--run", "W_s0", "--variant", "sum_seeds", "--train-set", "train6k", "--tag", "_6k", "--seeds"] + [str(s) for s in range(8)] + dr)
    elif what == "mkfinal":                                  # list of models for the single final scoring
        import glob
        want = ["P_s0", "W_s0", "J_s0"] + [f"S{k}_s0" for k in range(1, 6)] + ["S1c_s0", "L1_s0", "V9F_s1", "V9F_s2", "T6K_s0", "JS_s0", "JE_s0", "W_s1"]
        skip = set(sys.argv[2:])
        phys = [n for n in want if n not in skip and (n == "P_s0" or os.path.exists(os.path.join(V7, "runs", n, "final.json")))]
        br = {}
        for f in sorted(glob.glob(os.path.join(V9, "bridge", "*.json"))):
            n = os.path.basename(f)[:-5]; br.setdefault(n.rsplit("__h", 1)[0], []).append(n)
        fb = json.load(open(os.path.join(V9, "final_base.json"), encoding="utf-8"))["base"]
        ens = {f"mix_W_{fb}": br.get("sum_seeds__W_s0", []) + br.get(f"sum_seeds__{fb}", []), f"mix_dr_W_{fb}": br.get("sum_seeds_dr__W_s0", []) + br.get(f"sum_seeds_dr__{fb}", [])}
        json.dump(dict(physics=phys, bridges=br, ensembles=ens), open(os.path.join(V9, "final_models.json"), "w", encoding="utf-8"), indent=1)
        print("final models:", phys, {k: len(v) for k, v in br.items()}, flush=True)
    elif what == "precache":
        D = C.V5Data()
        for n in json.load(open(os.path.join(V9, "final_models.json"), encoding="utf-8")).get("physics", []):
            if n != "P_s0" and os.path.exists(os.path.join(V7, "runs", n, "final.json")):
                C9.cache_run(n, D, splits=("test", "band"))
    print("post", what, "done", flush=True)


if __name__ == "__main__":
    main()
