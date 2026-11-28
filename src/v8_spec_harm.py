"""v8: phase dependence of the MEAN SPECTRUM, measured vs physics vs LL^T (60 groups, 5,524 cases)."""
import os, sys, json, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8, v5_ref as R
from v8_common import V8, HARM, DEV

D = C.V5Data(); ms = np.asarray(D.train_mean("train")["spec"], dtype=np.float64)
groups = C8.build_groups(D)
mem = {k: np.load(os.path.join(V8, f"members_n{k}.npz")) for k in ("+0", "-10")}; gid = mem["+0"]["gid"]
ck = torch.load(os.path.join(C.CK5, "ref_llt_s0.pt"), map_location=DEV, weights_only=False)
net = R.build(False, D.torch("train")); net.load_state_dict(ck["state"]); net.eval()
def llt_spec(seeds, idx):
    with torch.no_grad():
        return net(R.make_x(torch.as_tensor(seeds, dtype=torch.float32, device=DEV), torch.as_tensor(idx, dtype=torch.float32, device=DEV), ck["mu"].to(DEV), ck["sd"].to(DEV)))[0].cpu().numpy().astype(np.float64)
SRC = ("data", "model", "model-10", "llt")
acc = {s: dict(tot=0.0, a0=0.0, h=np.zeros(len(HARM))) for s in SRC}
mt = {s: dict(a0=np.zeros(3), re=np.zeros(len(HARM)), ab=np.zeros(len(HARM)), pm=np.zeros(len(HARM))) for s in SRC[1:]}
pd = np.zeros(len(HARM)); n_all = 0; rng = np.random.default_rng(3)
for gi, g in enumerate(groups):
    ph = g["seeds"][:, 2:4].astype(np.float64); sel = gid == gi; n = len(ph)
    S = dict(data=np.asarray(D.pool["spec"][g["rows"]], dtype=np.float64), model=mem["+0"]["spec"][sel].astype(np.float64), **{"model-10": mem["-10"]["spec"][sel].astype(np.float64)}, llt=llt_spec(g["seeds"], g["idx"]))
    fit = {s: C8.harmonic_fit(ph, S[s][:, :, None]) for s in SRC}
    p = rng.permutation(n); fA = C8.harmonic_fit(ph[p[:n // 2]], S["data"][p[:n // 2]][:, :, None]); fB = C8.harmonic_fit(ph[p[n // 2:]], S["data"][p[n // 2:]][:, :, None])
    n_all += n
    acc["data"]["tot"] += ((S["data"] - ms) ** 2).mean(1).sum(); acc["data"]["a0"] += n * ((fA[0][:, 0] - ms) * (fB[0][:, 0] - ms)).mean()
    acc["data"]["h"] += n * 0.5 * np.real(fA[1][:, :, 0] * np.conj(fB[1][:, :, 0])).mean(1)
    Zd = fit["data"][1][:, :, 0]; ad = fit["data"][0][:, 0] - ms; pd += (np.abs(Zd) ** 2).sum(1)
    for s in SRC[1:]:
        acc[s]["tot"] += ((S[s] - ms) ** 2).mean(1).sum(); acc[s]["a0"] += n * ((fit[s][0][:, 0] - ms) ** 2).mean(); acc[s]["h"] += n * 0.5 * (np.abs(fit[s][1][:, :, 0]) ** 2).mean(1)
        Zm = fit[s][1][:, :, 0]; am = fit[s][0][:, 0] - ms
        mt[s]["a0"] += np.array([(ad * am).sum(), (ad ** 2).sum(), (am ** 2).sum()])
        gam = (Zd * np.conj(Zm)).sum(1); mt[s]["re"] += gam.real; mt[s]["ab"] += np.abs(gam); mt[s]["pm"] += (np.abs(Zm) ** 2).sum(1)
print("mean squared seed-specific spectrum per pixel (x 1e-3):   total | wavelength-only | phase-dependent (12 harmonics) | first harmonics (1,0) (0,1) (1,-1) (1,1) (2,0) (0,2) (2,-1) (1,-2)")
out = {}
for s in SRC:
    a = acc[s]; h = a["h"] / n_all * 1e3
    print(f"  {s:9s} {a['tot'] / n_all * 1e3:6.3f} | {a['a0'] / n_all * 1e3:6.3f} | {h.sum():6.3f} | " + " ".join(f"{v:.3f}" for v in h[:8]))
    out[s] = dict(total=a["tot"] / n_all, wavelength=a["a0"] / n_all, phase=float(a["h"].sum() / n_all), harmonics=(a["h"] / n_all).tolist())
for s in SRC[1:]:
    m = mt[s]; den = np.sqrt(pd * m["pm"])
    print(f"match {s:9s}: wavelength-only part {m['a0'][0] / math.sqrt(m['a0'][1] * m['a0'][2]):+.3f} | harmonics as is " + " ".join(f"{v:+.2f}" for v in (m['re'] / den)[:8]) + " | with free rotation " + " ".join(f"{v:.2f}" for v in (m['ab'] / den)[:8]))
    out[s]["match_wavelength"] = float(m["a0"][0] / math.sqrt(m["a0"][1] * m["a0"][2])); out[s]["match_harm"] = (m["re"] / den).tolist(); out[s]["match_harm_rot"] = (m["ab"] / den).tolist()
C.jdump(out, os.path.join(V8, "spec_harmonics.json"))
