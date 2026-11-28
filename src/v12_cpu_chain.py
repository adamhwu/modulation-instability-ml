"""v12 CPU lane: LightGBM residual models, run one after another on the CPU (no GPU), alongside the GPU queue.

    python src/v12_cpu_chain.py <ISO deadline>
Waits for the L1 predictions of R0, then runs the commands below in order (each script skips finished units).
results_v12/queue/STOP_CPU stops it after the current command.
"""
import os, sys, time, subprocess, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V12 = os.path.join(ROOT, "results_v12"); LOG = os.path.join(V12, "logs", "cpu_chain.log")
T = "14"
CMDS = [
    f"src/v12_r1.py --models gbt,knn+gbt --threads {T} --stage controls",
    f"src/v12_r2.py --base L1 --models gbt,knn+gbt --threads {T}",
    f"src/v12_r2.py --base S3 --models gbt,knn+gbt --threads {T}",
    f"src/v12_r2.py --base LLT --models gbt,knn+gbt --threads {T}",
    f"src/v12_r1.py --models gbt --threads {T} --stage perm",
    f"src/v12_r4.py --base L1 --models gbt,knn+gbt --threads {T}",
]


def log(s):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + s + "\n")


def main():
    deadline = datetime.datetime.fromisoformat(sys.argv[1])
    while not os.path.exists(os.path.join(V12, "cache", "pred_L1.npz")):
        time.sleep(30)
    time.sleep(20)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MI_DEV="cpu", CUDA_VISIBLE_DEVICES="")
    for c in CMDS:
        if datetime.datetime.now() > deadline or os.path.exists(os.path.join(V12, "queue", "STOP_CPU")):
            log("stop before: " + c); break
        log("START " + c)
        name = c.split()[0].split("/")[-1][:-3] + "_" + "_".join(x for x in c.split()[1:] if not x.startswith("-") and not x.isdigit())[:40]
        with open(os.path.join(V12, "logs", f"cpu_{name}.log"), "a", encoding="utf-8") as lf:
            rc = subprocess.call([sys.executable] + c.split(), cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
        log(f"END rc={rc} " + c)
    log("chain exit")


if __name__ == "__main__":
    main()
