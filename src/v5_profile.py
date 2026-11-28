"""v5 timing profile of one training step (GPU): where the time goes, with and without gradient checkpointing."""
import os, sys, time, math
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import train_v5 as T
from v5_common import DEV
from train import rmse


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    D = C.V5Data()
    tr = D.torch("train")
    for arm in sys.argv[1:] or ["a", "b2"]:
        model = T.build(arm, D, [55, 70] if arm == "c" else None)
        gen = torch.Generator().manual_seed(0)
        bank = model.draw_bank(256 * (2 if arm == "c" else 1), gen)
        bi = torch.arange(4, device=DEV)
        for ck in (True, False):
            ts = dict(fwd=[], dele=[], bwd=[])
            torch.cuda.reset_peak_memory_stats()
            try:
                for it in range(6):
                    sync(); t0 = time.time()
                    o = model(tr["seeds"][bi], tr["idx"][bi], bank, n_traj=16, use_ckpt=ck)
                    ls, lm = rmse(o["spec"], tr["spec"][bi]), rmse(o["map"], tr["map"][bi])
                    sync(); t1 = time.time()
                    dl = sum(model.del_terms(o))
                    loss = ls + lm + 0.1 * dl + sum(model.penalties().values())
                    if "cons" in o:
                        loss = loss + 0.1 * o["cons"].mean(0).sum()
                    sync(); t2 = time.time()
                    model.zero_grad(set_to_none=True)
                    loss.backward()
                    sync(); t3 = time.time()
                    if it >= 2:
                        ts["fwd"].append(t1 - t0); ts["dele"].append(t2 - t1); ts["bwd"].append(t3 - t2)
                print(f"arm {arm} ckpt {ck}: fwd {np.mean(ts['fwd']):.3f} del {np.mean(ts['dele']):.3f} bwd {np.mean(ts['bwd']):.3f} "
                      f"total {np.mean(ts['fwd']) + np.mean(ts['dele']) + np.mean(ts['bwd']):.3f} s | peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
            except torch.OutOfMemoryError as e:
                print(f"arm {arm} ckpt {ck}: OOM", flush=True)
            model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        with torch.no_grad():
            b2 = model.draw_bank(1024, gen)
            sync(); t0 = time.time()
            for _ in range(3):
                model(tr["seeds"][:4], tr["idx"][:4], b2, use_ckpt=False)
            sync(); print(f"arm {arm}: eval forward 4 cases x 1024 shots {(time.time() - t0) / 3:.3f} s", flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
