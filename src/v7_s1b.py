"""v7 S1b (added, no training): can the frozen BASE reach the data's seed structure at all?

Global offsets applied to every case: seed power {0, +3, +6, +10} dB x broadband input noise
{0, -10, -20, -30} dB.  All 70 non-band val cases, 1,024 shots.  Resumable.
Writes results_v7/s1b_capacity.json and capacity_scan.png.
"""
import os, sys, json, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
from v7_common import V7, DEV

SEED_DB, NOISE_DB = [0.0, 3.0, 6.0, 10.0], [0.0, -10.0, -20.0, -30.0]


def main():
    t0 = time.time()
    D = C.V5Data()
    va = D.torch("val_nb"); mean = D.train_mean("train")
    groups = C7.build_groups(D, n_groups=6, n_max=24, n_min=24)
    model = C7.build_v7(D, cond=dict(C7.NOMINAL), latent=True); model.eval()
    path = os.path.join(V7, "s1b_capacity.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for sdb in SEED_DB:
        for ndb in NOISE_DB:
            k = f"seed{sdb:+.0f}_noise{ndb:+.0f}"
            if k in res:
                continue

            def pf(sd, ix, shots, ns):
                z = torch.zeros(sd.shape[0], 4, device=DEV); z[:, 1] = sdb; z[:, 2] = ndb
                return C7.predict(model, sd, ix, shots, ns, z=z)
            met, _ = C7.structure_metrics(pf, va, groups, mean, shots=1024, n_g=len(groups), n_m=24)
            res[k] = dict(seed_db=sdb, noise_db=ndb, met=met)
            C.jdump(res, path)
            print(f"seed {sdb:+.0f} dB noise {ndb:+.0f} dB | skill {met['map_skill']:+.4f} spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} "
                  f"case_std {met['case_std']:.4f} phase {met['phase_sens']:.4f} flip {met['flip_ratio']:.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    # ---- plot: one line per seed offset (one hue, light -> dark), x = noise offset
    shades = ["#a9c4e6", "#6f9bd1", "#3b6fb6", "#1d3f73"]
    panels = [("map_skill", "val map skill", None), ("spec_rmse", "val spectrum RMSE", None), ("case_std", "case-to-case std of maps", 0.075), ("phase_sens", "phase sensitivity", 0.072)]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (key, ttl, tgt) in zip(axs, panels):
        for sdb, col in zip(SEED_DB, shades):
            y = [res[f"seed{sdb:+.0f}_noise{ndb:+.0f}"]["met"][key] for ndb in NOISE_DB]
            ax.plot(NOISE_DB, y, "-o", color=col, lw=2, ms=4, label=f"seed power {sdb:+.0f} dB")
        if tgt is not None:
            ax.axhline(tgt, color="#b4472f", ls="--", lw=1.2); ax.text(NOISE_DB[-1], tgt, f" data {tgt}", color="#b4472f", fontsize=8, va="bottom", ha="left")
        ax.set_title(ttl, fontsize=9, loc="left"); ax.set_xlabel("broadband input noise offset (dB)", fontsize=8); ax.invert_xaxis()
        ax.tick_params(labelsize=8); ax.grid(color="#e5e7eb", lw=0.6)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("S1b: frozen BASE with global seed-power and input-noise offsets (70 non-band val cases, 1,024 shots)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(V7, "capacity_scan.png"), dpi=150); plt.close(fig)
    print(f"S1b done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
