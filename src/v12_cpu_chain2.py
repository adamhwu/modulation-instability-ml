"""v12 CPU lane, part 2 (sequential after part 1, to avoid OpenMP contention between two LightGBM processes).

    python src/v12_cpu_chain2.py <ISO deadline>
Priority order; commands for the bridge wait for its predictions.  results_v12/queue/STOP_CPU stops it.
"""
import os, sys, time, subprocess, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V12 = os.path.join(ROOT, "results_v12"); LOG1 = os.path.join(V12, "logs", "cpu_chain.log"); LOG = os.path.join(V12, "logs", "cpu_chain2.log")
T = "14"
CMDS = [
    f"src/v12_r2.py --base L1 --models knn+gbt --groups G4w --schemes blocked --threads {T}",
    f"src/v12_r2.py --base S3 --models knn+gbt --groups G4w --schemes blocked --threads {T}",
    f"src/v12_r2.py --base LLT --models knn+gbt --groups G4w --schemes blocked --threads {T}",
    f"src/v12_r2.py --base BR --models gbt,knn+gbt --groups G1,G2,G3 --threads {T}",
    f"src/v12_r2.py --base L1 --models knn+gbt --groups G1,G2,G3,G4,G4w,G5 --schemes random --stack-random --threads {T}",
    f"src/v12_r2.py --base S3 --models knn+gbt --groups G1,G2,G3,G4,G4w,G5 --schemes random --stack-random --threads {T}",
    f"src/v12_r2.py --base LLT --models knn+gbt --groups G1,G2,G3,G4,G4w,G5 --schemes random --stack-random --threads {T}",
    f"src/v12_r4.py --base S3 --models gbt,knn+gbt --threads {T}",
    f"src/v12_r4.py --base LLT --models gbt,knn+gbt --threads {T}",
]


def log(s):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + s + "\n")


def main():
    deadline = datetime.datetime.fromisoformat(sys.argv[1])
    while "chain exit" not in (open(LOG1, encoding="utf-8").read() if os.path.exists(LOG1) else ""):
        time.sleep(20)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MI_DEV="cpu", CUDA_VISIBLE_DEVICES="", OMP_WAIT_POLICY="PASSIVE")
    for c in CMDS:
        if "--base BR" in c:
            while not os.path.exists(os.path.join(V12, "cache", "pred_BR.npz")) and datetime.datetime.now() < deadline:
                time.sleep(20)
        if datetime.datetime.now() > deadline or os.path.exists(os.path.join(V12, "queue", "STOP_CPU")):
            log("stop before: " + c); break
        log("START " + c)
        name = c.split()[0].split("/")[-1][:-3] + "_" + "_".join(x for x in c.split()[1:] if not x.startswith("-") and not x.isdigit())[:48]
        with open(os.path.join(V12, "logs", f"cpu2_{name}.log"), "a", encoding="utf-8") as lf:
            rc = subprocess.call([sys.executable] + c.split(), cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
        log(f"END rc={rc} " + c)
    log("chain exit")


if __name__ == "__main__":
    main()
