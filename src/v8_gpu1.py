"""v8 GPU job 1: model predictions for the diagnostics (frozen models, no training).
  val_variants.npz   70 val cases, 1,024 shots, for the BASE and for variants with groups of learned
                     corrections removed (step 6), at the calibrated input noise and 10 dB below it
  members_n*.npz     BASE on every case of 60 same-wavelength groups of the pool (512 shots)
  grid_n*.npz        BASE on an 8 x 8 grid of seed phases at each group's anchor wavelengths (256 shots)
Resumable: finished files are skipped.
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v8_common as C8
from v8_common import V8

NOISE = (-10.0, 0.0)
NG = 8


def main():
    t0 = time.time()
    D = C.V5Data()
    va = D.torch("val_nb")
    groups = C8.build_groups(D)
    f = os.path.join(V8, "val_variants.npz")
    if not os.path.exists(f):
        out = {}
        for v in C8.VARIANTS:
            m = C8.build(D, v)
            for nd in NOISE:
                s, mp = C8.predict(m, va["seeds"], va["idx"], 1024, 2024, noise_db=nd)
                out[f"{v}|{nd:+.0f}|spec"] = s.astype(np.float32); out[f"{v}|{nd:+.0f}|map"] = mp.astype(np.float16)
                print(f"val {v} noise {nd:+.0f} dB: spec {np.sqrt(((s - va['spec'].cpu().numpy()) ** 2).mean()):.4f} map {np.sqrt(((mp - va['map'].cpu().numpy()) ** 2).mean()):.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            del m
        np.savez_compressed(f, **out)
    model = C8.build(D, "base")
    seeds = np.concatenate([g["seeds"] for g in groups]); idx = np.concatenate([g["idx"] for g in groups])
    gid = np.concatenate([np.full(len(g["idx"]), i) for i, g in enumerate(groups)])
    ph = 2 * np.pi * np.arange(NG) / NG
    P1, P2 = np.meshgrid(ph, ph, indexing="ij")
    gseeds = np.concatenate([np.stack([np.full(NG * NG, g["anchor"][0]), np.full(NG * NG, g["anchor"][1]), P1.ravel(), P2.ravel()], 1) for g in groups])
    gidx = np.concatenate([np.full(NG * NG, float(np.median(g["idx"]))) for g in groups])
    for nd in NOISE:
        f = os.path.join(V8, f"members_n{nd:+.0f}.npz")
        if not os.path.exists(f):
            s, mp = C8.predict(model, seeds, idx, 512, 2024, noise_db=nd)
            np.savez_compressed(f, spec=s.astype(np.float32), map=mp.astype(np.float16), idx=idx, seeds=seeds, gid=gid)
            print(f"members noise {nd:+.0f} dB: {len(idx)} cases ({(time.time() - t0) / 60:.1f} min)", flush=True)
        f = os.path.join(V8, f"grid_n{nd:+.0f}.npz")
        if not os.path.exists(f):
            s, mp = C8.predict(model, gseeds, gidx, 256, 2025, noise_db=nd)
            np.savez_compressed(f, map=mp.astype(np.float16).reshape(len(groups), NG, NG, 82, 82), anchors=np.array([g["anchor"] for g in groups]))
            print(f"grid noise {nd:+.0f} dB: {len(gidx)} cases ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"gpu1 done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
