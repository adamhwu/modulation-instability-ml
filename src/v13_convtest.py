"""v13 S0 check: the metric conventions recomputed from scratch in the paper's own units on the rebuild's val_nb
predictions, compared with src/v13_common.py.

    MI_DEV=cpu python src/v13_convtest.py
Independent path: raw spectra (h5 units) / dataset max (C1) or min-max (C2); maps (rho+1)/2 as 6,724-vectors (C1) or
min-max over the dataset (C2); per-case RMSE averaged.  C0 recomputed as pooled RMSE in our units, off-diagonal.
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_common as V
import v13_rebuild as RB


def main():
    D = V.get_data(); K = D.K
    lab = V.labels(D, D.idx["val_nb"], maps=True)
    raw = np.asarray(D.ds.raw["spec"][D.idx["val_nb"]], dtype=np.float64)
    out = {}
    for task in ("T1", "T2", "T3", "T4", "T56"):
        f = os.path.join(RB.RB, f"{task}_rb_s0_val.npy")
        if not os.path.exists(f):
            continue
        y = np.load(f).astype(np.float64); kout = RB.SPEC[task][1]
        got = RB.score(D, task, y, lab)[kout] if kout != "seeds" else None
        if kout == "spec":
            p_raw = y / V.factors(D)["f1"] * K["spec_norm"]                        # back to h5 units
            c1 = np.sqrt(((p_raw / K["spec_gmax"] - raw / K["spec_gmax"]) ** 2).mean(1)).mean()
            rng_ = K["spec_gmax"] - K["spec_gmin"]
            c2 = np.sqrt((((p_raw - K["spec_gmin"]) / rng_ - (raw - K["spec_gmin"]) / rng_) ** 2).mean(1)).mean()
            c3 = np.abs(p_raw / K["spec_gmax"] - raw / K["spec_gmax"]).mean(1).mean()
            c0 = np.sqrt(((p_raw - raw) ** 2).mean()) / K["spec_norm"]
        elif kout == "map":
            P = y.reshape(-1, 6724); T = lab["map"].reshape(-1, 6724).astype(np.float64)
            c1 = np.sqrt(((P - T) ** 2).mean(1)).mean()
            r_ = K["map_max"] - K["map_min"]
            c2 = np.sqrt(((((P - K["map_min"]) / r_) - ((T - K["map_min"]) / r_)) ** 2).mean(1)).mean()
            c3 = np.abs(P - T).mean(1).mean()
            off = ~np.eye(82, dtype=bool).ravel()
            c0 = np.sqrt(((P - T)[:, off] ** 2).mean())
        else:
            pr = RB.decode(D, "seeds", y); lam, dphi = V.seed_targets(D, lab["seeds"])
            e = pr["lam"] - lam
            ep = np.angle(np.exp(1j * (pr["dphi"] - dphi)))
            out[task] = dict(lam_C1_scratch=float(np.abs(e).mean()), lam_C1_lib=V.summarize(V.pc_lam(pr["lam"], lam))["C1"],
                             phi_C1_scratch=float(np.abs(ep).mean() / np.pi), phi_C1_lib=V.summarize(V.pc_phi(pr["dphi"], dphi))["C1"],
                             phi_deg=float(np.degrees(np.abs(ep)).mean()), lam_pm=float(np.abs(e).mean() * (K["lam_max"] - K["lam_min"]) * 1000))
            assert abs(out[task]["lam_C1_scratch"] - out[task]["lam_C1_lib"]) < 1e-12
            assert abs(out[task]["phi_C1_scratch"] - out[task]["phi_C1_lib"]) < 1e-12
            continue
        sc = dict(C0=c0, C1=c1, C2=c2, C3=c3)
        out[task] = {c: dict(scratch=float(sc[c]), lib=got[c]) for c in sc}
        for c in sc:
            assert abs(sc[c] - got[c]) < 1e-9 * max(1, abs(sc[c])), (task, c, sc[c], got[c])
    V.jdump(out, os.path.join(V.V13, "convtest.json"))
    print(json.dumps(out, indent=1))
    print("conventions agree with the from-scratch paper-unit computation on", list(out))


if __name__ == "__main__":
    main()
