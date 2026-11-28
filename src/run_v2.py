"""v2 orchestrator (axis fix, seeds, learning curve, DEL experiment).

Job queue with dependencies; up to `max_heavy` physics jobs and `max_light` MLP jobs run
concurrently on the GPU.  Budgets are in optimiser steps, so concurrency only changes wall
time, not what a run computes.  results_v2/plan_v2.json is re-read every loop (deadline,
slots, disabled jobs).  Finished jobs (final.json) are skipped; interrupted ones resume from
their checkpoint.  The test set is evaluated once, by final_eval.py, after training ends.
"""
import os, sys, json, time, subprocess, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_v2")
OLD = os.path.join(ROOT, "results")
PY = sys.executable
SRC = os.path.join(ROOT, "src")
os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
LOG = os.path.join(RES, "run_v2.log")
PLAN = os.path.join(RES, "plan_v2.json")
ENV = dict(os.environ, MI_RES=RES, PYTHONUNBUFFERED="1")

AX = ["--det-shift", "0.8", "--fix-shift", "--edge"]       # corrected detector axis
OLD_A = os.path.join(OLD, "checkpoints", "A_best.pt")


def log(*a):
    s = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def done(name):
    return os.path.exists(os.path.join(RES, name, "final.json"))


def fin(name):
    return json.load(open(os.path.join(RES, name, "final.json")))


def tr(name, variant, steps, ev, extra, B=8, init=None, deps=(), prio=50, est=20.0, stages=None):
    cmd = [PY, os.path.join(SRC, "train.py"), "--name", name, "--variant", variant,
           "--budget-min", "240", "--steps", str(steps), "--eval-every", str(ev), "--B", str(B)] + AX + extra
    if init:
        cmd += ["--init-from", init]
    if stages:
        cmd += ["--stages", stages]
    return dict(name=name, cmd=cmd, deps=list(deps), prio=prio, est=est, heavy=True)


def mlp(name, seed, n, epochs, prio, est):
    cmd = [PY, os.path.join(SRC, "baselines.py"), "mlp_seed", name, str(seed), str(n), str(epochs)]
    return dict(name=name, cmd=cmd, deps=[], prio=prio, est=est, heavy=False)


def lc_job(prio):
    """Learning-curve point at 3000 cases for the better of B / ABC (mean val over seeds)."""
    def build():
        def mean_sum(v):
            xs = [fin(f"{v}_s{s}") for s in range(3) if done(f"{v}_s{s}")]
            return sum(x["val_spec_rmse"] + x["val_map_rmse"] for x in xs) / max(len(xs), 1) if xs else 9.9
        b, abc = mean_sum("B"), mean_sum("ABC")
        v = "ABC" if abc < b else "B"
        log(f"learning curve: mean val sum B {b:.4f} ABC {abc:.4f} -> {v} at 3000 cases")
        extra = ["--seed", "0", "--train-n", "3000"]
        if v == "ABC":
            j = tr("LC_n3000", "ABC", 3600, 300, extra + ["--del-lambda", "0.1"], B=4, init="A_fix")
        else:
            j = tr("LC_n3000", "B", 2400, 200, extra, B=8, init="A_fix")
        return j["cmd"]
    deps = [f"{v}_s{s}" for v in ("B", "ABC") for s in range(3)]
    return dict(name="LC_n3000", cmd=build, deps=deps, prio=prio, est=60.0, heavy=True, soft_deps=True)


def c_job(cond, seed, prio):
    extra = ["--seed", str(seed)]
    if cond == "del":
        extra += ["--del-lambda", "0.1"]
    elif cond == "del1":
        extra += ["--del-lambda", "1.0"]
    elif cond == "del1fix":
        extra += ["--del-lambda", "1.0", "--freeze-gp0"]
    elif cond == "nonefix":
        extra += ["--freeze-gp0"]
    elif cond == "phase":
        extra += ["--phase-only"]
    elif cond == "l2":
        extra += ["--c-l2", "1.0"]
    est = 30.0 if cond.startswith("del") else 27.0
    return tr(f"C{cond}_s{seed}", "C", 2500, 250, extra, B=4, init=OLD_A, prio=prio, est=est)


def jobs():
    J = [tr("A_fix", "A", 2400, 200, ["--seed", "0"], B=8, init=OLD_A, prio=0, est=36.0, stages="A2")]
    for c in ("none", "del", "phase", "l2"):
        J.append(c_job(c, 0, 1))
    for s in range(3):
        J.append(mlp(f"mlp_s{s}", s, 0, 4000, 2, 4.0))
    for s in range(3):
        # 00:20 replan after the 1 h 48 min standby: required list first (axis rerun + seeds,
        # learning curve), then DEL repeats; seed-2 controls are cut first if time runs out
        p = 2 if s == 0 else 3
        J.append(tr(f"B_s{s}", "B", 1200, 100, ["--seed", str(s)], B=8, init="A_fix", deps=["A_fix"], prio=p, est=30.0))
        J.append(tr(f"ABC_s{s}", "ABC", 1800, 150, ["--seed", str(s), "--del-lambda", "0.1"], B=4, init="A_fix",
                    deps=["A_fix"], prio=p, est=32.0))
    for s in range(3):
        J.append(mlp(f"mlp_n3000_s{s}", s, 3000, 1000, 4, 13.0))
    J.append(lc_job(4))
    for c in ("none", "del", "phase", "l2"):
        J.append(c_job(c, 1, 5))
    # 00:52: Cdel_s0 showed lambda=0.1 delays but does not prevent the gain-driven blow-up;
    # add lambda=1 (dose-response).  Order: del1 s0,s1 > none/del s2 > del1 s2 > phase/l2 s2
    J.append(c_job("del1", 0, 6)); J.append(c_job("del1", 1, 6))
    J.append(c_job("none", 2, 7)); J.append(c_job("del", 2, 7))
    J.append(c_job("del1", 2, 8))
    # 03:58: blown-up runs all had gamma*P0 drifting up (53-60 /km).  Causal test: same seeds,
    # gamma*P0 frozen.  Replaces L2 seed 2 (L2 already unreliable on both seeds).
    J.append(c_job("phase", 2, 9))
    J.append(c_job("nonefix", 0, 9)); J.append(c_job("del1fix", 1, 9))
    J.append(c_job("l2", 2, 10))
    return J


def plan():
    d = dict(deadline="2026-11-10T05:15:00", max_heavy=2, max_light=1, slowdown=1.0, disabled=[])
    if os.path.exists(PLAN):
        d.update(json.load(open(PLAN)))
    else:
        json.dump(d, open(PLAN, "w"), indent=1)
    return d


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def main():
    J = jobs()
    running = {}      # name -> (Popen or pid, job, t0)
    skipped = set()
    log("run_v2 start;", len(J), "jobs")
    # adopt jobs still running from a previous orchestrator
    for j in J:
        pf = os.path.join(RES, j["name"], "job.pid")
        if not os.path.exists(pf):
            pf = os.path.join(RES, j["name"], "train.pid")
        if os.path.exists(pf) and not done(j["name"]):
            try:
                pid = int(open(pf).read().strip() or 0)
            except ValueError:
                pid = 0
            if pid and pid_alive(pid):
                running[j["name"]] = (pid, j, time.time())
                log(f"adopted running {j['name']} (pid {pid})")
    while True:
        P = plan()
        deadline = datetime.datetime.fromisoformat(P["deadline"])
        # reap
        for name in list(running):
            h, j, t0 = running[name]
            alive = (h.poll() is None) if hasattr(h, "poll") else pid_alive(h)
            if not alive:
                del running[name]
                if done(name):
                    f = fin(name)
                    log(f"DONE {name} in {(time.time()-t0)/60:.1f} min: val spec {f['val_spec_rmse']:.4f} "
                        f"map {f['val_map_rmse']:.4f}")
                else:
                    log(f"FAILED {name} (see logs/{name}.out)")
                    skipped.add(name)
        pending = [j for j in J if not done(j["name"]) and j["name"] not in running
                   and j["name"] not in skipped and j["name"] not in P["disabled"]]
        if not pending and not running:
            break
        now = datetime.datetime.now()
        n_heavy = sum(1 for _, j, _ in running.values() if j["heavy"])
        n_light = sum(1 for _, j, _ in running.values() if not j["heavy"])
        for j in sorted(pending, key=lambda x: x["prio"]):
            if j["heavy"] and n_heavy >= P["max_heavy"]:
                continue
            if not j["heavy"] and n_light >= P["max_light"]:
                continue
            deps_ok = all(done(d) or (j.get("soft_deps") and (d in skipped or d in P["disabled"]))
                          for d in j["deps"])
            if any(d in skipped or d in P["disabled"] for d in j["deps"]) and not j.get("soft_deps"):
                skipped.add(j["name"]); log(f"SKIP {j['name']}: dependency skipped/failed"); continue
            if not deps_ok:
                continue
            need = j["est"] * (P["slowdown"] if j["heavy"] else 1.0)
            if now + datetime.timedelta(minutes=need) > deadline:
                skipped.add(j["name"]); log(f"SKIP {j['name']}: needs ~{need:.0f} min, past deadline")
                continue
            cmd = j["cmd"]() if callable(j["cmd"]) else j["cmd"]
            os.makedirs(os.path.join(RES, j["name"]), exist_ok=True)
            out = open(os.path.join(RES, "logs", f"{j['name']}.out"), "a", encoding="utf-8")
            pr = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT)
            running[j["name"]] = (pr, j, time.time())
            open(os.path.join(RES, j["name"], "job.pid"), "w").write(str(pr.pid))
            log(f"START {j['name']} (pid {pr.pid}, prio {j['prio']}, est {need:.0f} min)")
            if j["heavy"]:
                n_heavy += 1
            else:
                n_light += 1
        json.dump(dict(running=list(running), skipped=sorted(skipped), at=time.strftime("%H:%M:%S")),
                  open(os.path.join(RES, "queue_state.json"), "w"), indent=1)
        time.sleep(15)
    log("training finished; skipped:", sorted(skipped))
    json.dump(sorted(skipped), open(os.path.join(RES, "skipped.json"), "w"))
    log("running final_eval (test set, once)")
    subprocess.run([PY, os.path.join(SRC, "final_eval.py")], env=ENV, cwd=ROOT,
                   stdout=open(os.path.join(RES, "logs", "final_eval.out"), "a"), stderr=subprocess.STDOUT)
    log("run_v2 finished")


if __name__ == "__main__":
    main()
