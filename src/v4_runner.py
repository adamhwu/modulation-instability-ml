"""v4 GPU job queue: runs ONE job at a time, so two GPU jobs can never overlap.

    python src/v4_runner.py <ISO deadline>
Jobs are files results_v4/queue/NNN_name.cmd holding one command line (run from the project root).
Markers: .running (started), .done / .fail (exit code).  A job left .running by a crash/restart is
re-run first (all v4 training jobs resume from their checkpoints).  A failed job is retried up to
2 more times.  Touch results_v4/queue/STOP to stop after the current job.
"""
import os, sys, time, subprocess, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, "results_v4", "queue")
LOGS = os.path.join(ROOT, "results_v4", "logs")
os.makedirs(Q, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
PY = sys.executable


def log(s):
    line = time.strftime("%H:%M:%S ") + s
    print(line, flush=True)
    with open(os.path.join(LOGS, "runner.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def pending():
    jobs = sorted(f for f in os.listdir(Q) if f.endswith(".cmd"))
    out = []
    for j in jobs:
        b = os.path.join(Q, j[:-4])
        if os.path.exists(b + ".done"):
            continue
        tries = int(open(b + ".fail").read().split()[0]) if os.path.exists(b + ".fail") else 0
        if tries >= 3:
            continue
        out.append((j, tries))
    return out


def main():
    deadline = datetime.datetime.fromisoformat(sys.argv[1])
    log(f"runner start, deadline {deadline}")
    while datetime.datetime.now() < deadline:
        if os.path.exists(os.path.join(Q, "STOP")):
            log("STOP file found"); break
        p = pending()
        if not p:
            time.sleep(15); continue
        j, tries = p[0]
        b = os.path.join(Q, j[:-4])
        cmd = open(os.path.join(Q, j)).read().strip()
        open(b + ".running", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log(f"START {j} (try {tries + 1}): {cmd}")
        t0 = time.time()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        with open(os.path.join(LOGS, j[:-4] + ".log"), "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} try {tries + 1}: {cmd}\n"); lf.flush()
            rc = subprocess.call(cmd.replace("python ", f'"{PY}" ', 1), shell=True, cwd=ROOT, stdout=lf,
                                 stderr=subprocess.STDOUT, env=env)
        dt = (time.time() - t0) / 60
        os.remove(b + ".running")
        if rc == 0:
            open(b + ".done", "w").write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {dt:.1f} min")
            log(f"DONE  {j} in {dt:.1f} min")
        else:
            open(b + ".fail", "w").write(f"{tries + 1} rc={rc} {time.strftime('%H:%M:%S')}")
            log(f"FAIL  {j} rc={rc} after {dt:.1f} min (try {tries + 1})")
    log("runner exit")


if __name__ == "__main__":
    main()
