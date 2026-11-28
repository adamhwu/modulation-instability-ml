"""v6 shared helpers: paths, physics-statistics cache, loaders for trained v5/v6 physics runs.

Same data sets as v5 (results_v5/sets_v5.npz): 2,989 non-band training cases, 70 non-band val cases
for selection, standard test (200) and the 1,000-case band set, labels of the last two locked until
src/v6_final.py.

Physics-statistics cache (outside OneDrive, C:/Users/areeb/ml4sci_data/v6_cache/<run>_<set>.npz):
  spec (n, 82)      physics mean spectrum (paper units, incl. background)
  map  (n, 82, 82)  physics Pearson map in [0, 1]
  idx  (n,)         case numbers
computed with 1,024 shots; noise seed 2024 for train / val_nb, 2025 for test / band (the seed used
for physics models in every final scoring since v2).  Computing it reads only seeds and case
indices, never labels.
"""
import os, sys, json, glob
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
from v5_common import DEV, ROOT

V6 = os.path.join(ROOT, "results_v6"); CK6 = os.path.join(V6, "checkpoints")
CACHE6 = r"C:\Users\areeb\ml4sci_data\v6_cache"
for _d in (V6, CK6, CACHE6, os.path.join(V6, "runs"), os.path.join(V6, "bridge"), os.path.join(V6, "queue"), os.path.join(V6, "logs")):
    os.makedirs(_d, exist_ok=True)
V5RUNS, V5CK = os.path.join(C.V5, "runs"), C.CK5
V6RUNS = os.path.join(V6, "runs")
SHOTS = 1024
NOISE = dict(train=2024, val_nb=2024, train300=2024, test=2025, band=2025)


def run_dirs(name):
    """-> (run dir, checkpoint dir) for a v6 or v5 physics run name."""
    for rd, ck in ((V6RUNS, CK6), (V5RUNS, V5CK)):
        if os.path.exists(os.path.join(rd, name, "final.json")):
            return rd, ck
    raise FileNotFoundError(name)


def load_physics(name, D):
    """Load a finished v5 or v6 physics run (best-on-val state), eval mode."""
    rd, ck = run_dirs(name)
    fin = json.load(open(os.path.join(rd, name, "final.json"), encoding="utf-8"))
    st = torch.load(os.path.join(ck, f"{name}_best.pt"), map_location=DEV, weights_only=False)
    if rd == V6RUNS:
        import train_v6 as T6
        model = T6.build_from_args(fin["args"], D, st.get("split_bounds"))
    else:
        import train_v5 as T
        model = T.build(fin["arm"], D, st.get("split_bounds") or None)
    model.load_state_dict(st["model"], strict=False)
    model.eval()
    return model, fin


def cache_path(name, split):
    return os.path.join(CACHE6, f"{name}_{split}.npz")


def load_cache(name, split):
    z = np.load(cache_path(name, split))
    return dict(spec=z["spec"], map=z["map"], idx=z["idx"])
