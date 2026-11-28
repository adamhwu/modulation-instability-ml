"""Cache physics statistics (mean spectrum, Pearson map; 1,024 shots) of trained physics runs.

    python src/v6_cache.py b2_s0 b2_s1 a_s0 ...            # sets: train val_nb test band
    python src/v6_cache.py --routes b2_s0 ...              # also each route's own spectrum and map
Reads only seeds and case indices (no labels).  Skips files that exist.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v6_common as C6
import train_v5 as T
from v5_common import DEV


def main():
    routes = "--routes" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    D = C.V5Data()
    for name in names:
        model = None
        for split in ("train", "val_nb", "test", "band"):
            p = C6.cache_path(name + ("_routes" if routes else ""), split)
            if os.path.exists(p):
                continue
            if model is None:
                model, fin = C6.load_physics(name, D)
                if getattr(model, "bridge", None) is not None:
                    model.bridge_on = False                      # joint runs: cache the physics alone
            inp = D.torch_inputs(split)
            t0 = time.time()
            pr = T.predict(model, inp["seeds"], inp["idx"], C6.SHOTS, C6.NOISE[split], B=4, per_route=routes)
            out = dict(spec=pr["spec"].astype(np.float32), map=pr["map"].astype(np.float32), idx=D.idx[split])
            if routes:
                for r, (sp, mp) in enumerate(pr["routes"]):
                    out[f"spec_R{r + 1}"] = sp.astype(np.float32); out[f"map_R{r + 1}"] = mp.astype(np.float32)
            tmp = p + ".tmp.npz"
            np.savez(tmp, **out)
            os.replace(tmp, p)
            print(f"[{name}] {split}: {len(D.idx[split])} cases in {time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
