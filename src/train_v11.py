"""v11 physics training = the v10 trainer (src/train_v10.py) writing to results_v11, plus v11 options that
src/v11_model.py installs before the model is built (see that file).  Same command line as train_v10.py.

    python src/train_v11.py --name P_long --mode single --zb uniform:24 --width 1.1893 --steps 15000
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v10 as T10
from v5_common import ROOT

V11 = os.path.join(ROOT, "results_v11")
T10.V10 = V11; T10.RUNS = os.path.join(V11, "runs"); T10.CK = os.path.join(V11, "checkpoints")
for d_ in (T10.RUNS, T10.CK):
    os.makedirs(d_, exist_ok=True)

if __name__ == "__main__":
    try:
        import v11_model  # noqa: F401  (optional: installs the v11 options; absent for the plain base run)
        v11_model.install(sys.argv)
    except ImportError:
        pass
    T10.main()
