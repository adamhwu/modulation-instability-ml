"""v15 ambiguity share for the inverse tasks (5-6).

    python src/v15_ambig.py --exp 2 --part val --names E2_T56_R6k_cnn_h0 E2_T56_R6k_cnn_h1 --fwd P2_T2_R6k_s0 P2_T2_R6k_s1 P2_T2_R6k_s2
Question per case: could the measured map tell the model's own best candidate from its nearest rivals?
  proposal   = the inverse model's seed estimate (ranked wavelengths, absolute phases from its sin/cos outputs).
  rivals     = phase rivals: one seed's phase moved by 45 ... 315 deg (so the phase differences change);
               wavelength rivals: one seed moved by +-0.25 nm or +-0.5 nm (5% / 10% of the sampled range).
  forward    = a seeds -> map network trained on real data of the rung (the same-budget task-2 baseline ensemble).
  noise floor: the residual bank R = measured - forward(true seeds) on VAL1k.  For a rival, dM = forward(rival) -
               forward(proposal); the noise along that direction is s = std_k <R_k, dM/|dM|>; d' = |dM| / s.
A case is AMBIGUOUS for phase (wavelength) when its most confusable phase (wavelength) rival has d' < 1, i.e. the two
candidates' maps differ by less than one standard deviation of the measurement + model noise in the direction that
separates them.  d' < 2 is reported as well.  With --part P3k / P3k4 this reads held-out labels to split the errors
by the flag, so it runs only after the FINAL scoring (it needs MI_TEST_UNLOCK=1 set by the caller).
"""
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v14_common as W
import v15_common as U
import v15_tasks as TK
import v15_paper as PP
from v5_common import DEV

IU = np.triu_indices(82, 1)


def forward_maps(E, nets, seeds):
    X = PP.encode(E, "seeds", dict(seeds=seeds), "in").astype(np.float32)
    y = np.mean([PP.RB.predict(m, X) for m in nets], 0)
    return y.reshape(len(y), 82, 82)[:, IU[0], IU[1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=2); ap.add_argument("--part", default="val"); ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--fwd", nargs="+", required=True); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    E = U.Exp(a.exp); ns = E.ns
    nets = [PP.load(nm)[0] for nm in a.fwd]
    va = E.labels("val")
    R = torch.as_tensor(va["map"][:, IU[0], IU[1]] - forward_maps(E, nets, va["seeds"]), dtype=torch.float32, device=DEV)      # (1000, 3321)
    R = R - R.mean(0, keepdim=True)
    floor_rms = float(torch.sqrt((R ** 2).mean()))
    lab = va if a.part == "val" else E.labels(a.part)
    y = np.mean([TK.predict(nm, E, lab).astype(np.float32) for nm in a.names], 0)
    lam_n = np.clip(y[:, :ns], 0, 1); ph = np.arctan2(y[:, ns:2 * ns], y[:, 2 * ns:3 * ns])
    lam = E.K["lam_min"] + lam_n * (E.K["lam_max"] - E.K["lam_min"])
    prop = np.concatenate([lam, ph], 1); n = len(prop)
    M0 = torch.as_tensor(forward_maps(E, nets, prop), device=DEV)

    def dprime(alt):
        dM = torch.as_tensor(forward_maps(E, nets, alt), device=DEV) - M0
        nrm = torch.sqrt((dM ** 2).sum(1)).clamp_min(1e-9); out = torch.empty(n, device=DEV)
        for i in range(0, n, 500):
            u = dM[i:i + 500] / nrm[i:i + 500, None]
            out[i:i + 500] = nrm[i:i + 500] / (u @ R.T).std(1).clamp_min(1e-9)
        return out.cpu().numpy()

    dp_phase, dp_lam = [], []
    for j in range(1, ns):                                   # phase rivals: seed j (ranked) moved; seed 0 is the reference
        for dg in range(45, 360, 45):
            alt = prop.copy(); alt[:, ns + j] += np.radians(dg); dp_phase.append(dprime(alt))
    for j in range(ns):
        for dl in (-0.5, -0.25, 0.25, 0.5):
            alt = prop.copy(); alt[:, j] = np.clip(alt[:, j] + dl, E.K["lam_min"], E.K["lam_max"])
            ok = np.abs(alt[:, j] - prop[:, j]) > 0.2
            d = dprime(alt); d[~ok] = np.inf; dp_lam.append(d)
    dmin_p, dmin_l = np.min(dp_phase, 0), np.min(dp_lam, 0)
    out = dict(exp=a.exp, part=a.part, n=int(n), names=a.names, fwd=a.fwd, floor_rms=floor_rms,
               share_phase={"d<1": float((dmin_p < 1).mean()), "d<2": float((dmin_p < 2).mean())},
               share_lam={"d<1": float((dmin_l < 1).mean()), "d<2": float((dmin_l < 2).mean())},
               dprime_median=dict(phase=float(np.median(dmin_p)), lam=float(np.median(dmin_l))))
    # errors split by the flag (labels of this part)
    lam_p, dphi_p = W.seed_decode(y, ns, "diff")
    L, P = W.pc_seeds(lam_p, dphi_p, W.lam_true(E.K, lab["seeds"], ns), W.dphi_true(lab["seeds"], ns), E.K["lam_max"] - E.K["lam_min"])
    for nm_, flag, pc in (("phase", dmin_p < 1, P["C1"]), ("lam", dmin_l < 1, L["C1"])):
        out[f"C1_{nm_}"] = dict(all=100 * float(pc.mean()), ambiguous=100 * float(pc[flag].mean()) if flag.any() else None,
                                clear=100 * float(pc[~flag].mean()) if (~flag).any() else None)
    U.jdump(out, os.path.join(U.V15, f"ambiguity_E{a.exp}_{a.part}{a.tag}.json"))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
