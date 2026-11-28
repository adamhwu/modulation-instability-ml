"""Run every model/variant in priority order under a global wall-clock deadline.

Each step is a subprocess; finished steps (results/<name>/final.json) are skipped, and
an interrupted step resumes from results/checkpoints/<name>.pt.  Re-running this
script after an interruption therefore continues where it stopped.
"""
import os, sys, json, time, subprocess, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PY = sys.executable
LOG = os.path.join(RES, "run_all.log")
PLAN_FILE = os.path.join(RES, "plan.json")


def log(*a):
    s = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def done(name):
    return os.path.exists(os.path.join(RES, name, "final.json"))


def final(name):
    return json.load(open(os.path.join(RES, name, "final.json")))


def note_skip(name, why):
    p = os.path.join(RES, "skipped.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[name] = dict(reason=why, at=time.strftime("%H:%M"))
    json.dump(d, open(p, "w"), indent=1)
    log(f"SKIP {name}: {why}")


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def wait_if_running(name):
    """If a train.py for this step is already running (e.g. orchestrator restarted), wait for it."""
    pf = os.path.join(RES, name, "train.pid")
    if not os.path.exists(pf):
        return
    pid = int(open(pf).read().strip() or 0)
    if pid and pid_alive(pid):
        log(f"{name} already running (pid {pid}); waiting for it")
        while pid_alive(pid):
            time.sleep(20)
        log(f"{name} (pid {pid}) finished")


def run_step(name, args, budget_min, deadline, min_frac=0.5):
    wait_if_running(name)
    if done(name):
        log(f"{name} already done")
        return True
    remaining = (deadline - time.time()) / 60
    if remaining < budget_min * min_frac:
        note_skip(name, f"behind schedule: {remaining:.0f} min left < {budget_min*min_frac:.0f} min needed")
        return False
    b = min(budget_min, remaining - 2)
    cmd = [PY, os.path.join(ROOT, "src", "train.py"), "--name", name, "--budget-min", f"{b:.1f}"] + args
    log("RUN", " ".join(cmd[1:]))
    r = subprocess.run(cmd, cwd=ROOT)
    log(f"{name} exit code {r.returncode}")
    return r.returncode == 0 and done(name)


def score(name):
    f = final(name)
    return f["val_spec_rmse"] + f["val_map_rmse"]


def main():
    P = lambda: json.load(open(PLAN_FILE))       # re-read before each step (editable mid-run)
    plan = P()
    deadline = lambda: datetime.datetime.fromisoformat(P()["deadline"]).timestamp()
    layers = str(plan.get("layers", 154))
    B = str(plan.get("B", 8))
    log(f"run_all start; deadline {plan['deadline']}; layers {layers}")

    # priority 1: baselines
    for what, nm in (("mean", "mean_predictor"), ("nominal", "nominal"), ("mlp", "mlp")):
        if not done(nm):
            log("RUN baselines", what)
            subprocess.run([PY, os.path.join(ROOT, "src", "baselines.py"), what], cwd=ROOT)

    # priority 2: A
    okA = run_step("A", ["--variant", "A", "--layers", layers, "--B", B], P()["budget_A"], deadline(), 0.4)
    if not okA:
        log("A failed; stopping")
        return
    # priority 3: B (warm start from A)
    run_step("B", ["--variant", "B", "--init-from", "A", "--layers", layers, "--B", B],
             P()["budget_B"], deadline(), 0.4)
    # priority 4: C lambda sweep (warm start from A)
    for lam in P().get("c_lambdas", [0.0, 0.1, 1.0]):
        nm = f"C_lam{lam:g}"
        run_step(nm, ["--variant", "C", "--init-from", "A", "--layers", layers, "--B", str(P().get("B_C", "4")),
                      "--del-lambda", str(lam)], P()["budget_C"], deadline(), 0.5)
    # conditional: penalty on B if any lambda>0 beats A on validation (use the best such lambda)
    lams = [l for l in P().get("c_lambdas", []) if l > 0 and done(f"C_lam{l:g}")]
    winners = sorted([l for l in lams if score(f"C_lam{l:g}") < score("A")], key=lambda l: score(f"C_lam{l:g}"))
    best_lam = winners[0] if winners else (min(lams, key=lambda l: score(f"C_lam{l:g}")) if lams else 0.1)
    if winners and done("B"):
        run_step(f"B_del{best_lam:g}", ["--variant", "B", "--init-from", "A", "--layers", layers, "--B", B,
                                        "--del-lambda", str(best_lam)], P().get("budget_Bdel", 25), deadline(), 0.5)
    elif not winners:
        log("no lambda>0 beat A on val; penalty-on-A/B step not triggered")
    # combined A+B+C (+DEL with the best lambda>0), warm start from B
    if P().get("abc", True) and done("B"):
        run_step("ABC", ["--variant", "ABC", "--init-from", "B", "--layers", layers, "--B", str(P().get("B_C", "4")),
                         "--del-lambda", str(best_lam)], P().get("budget_ABC", 25), deadline(), 0.6)
    # optional: B with switch at 1/2
    if P().get("b_half", True):
        run_step("B_half", ["--variant", "B", "--init-from", "A", "--layers", layers, "--B", B,
                            "--b-switch", "0.5"], P().get("budget_B_half", 30), deadline(), 0.6)
    log("run_all finished")


if __name__ == "__main__":
    main()
