"""Run several python command lines one after another (one queue job). Usage: python src/v15_multi.py "src/a.py args" "src/b.py args" ...
A failing command is reported and the rest still run; exit code 1 if any failed."""
import sys, subprocess, shlex, time
bad = 0
for c in sys.argv[1:]:
    t0 = time.time(); print(f"\n##### {c}", flush=True)
    rc = subprocess.call([sys.executable] + shlex.split(c))
    print(f"##### rc={rc} in {(time.time() - t0) / 60:.1f} min", flush=True); bad += rc != 0
sys.exit(1 if bad else 0)
