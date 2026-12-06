"""v15: VAL-only pools of stored bridge families (CPU).   python src/v15_bpool.py 4 "B44_R6k__P4a" "B4n4_R28k__none" [w1 w2]"""
import sys, glob, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, v15_common as U
exp = int(sys.argv[1]); fams = [a for a in sys.argv[2:] if not a.replace(".", "").isdigit()]; ws = [float(a) for a in sys.argv[2:] if a.replace(".", "").isdigit()]
E = U.Exp(exp); va = E.labels("val"); P = []
for f in fams:
    fs = sorted(glob.glob(os.path.join(U.V15, "bridge", f + "__h*_val.npz")))
    S = np.mean([np.load(x)["spec"] for x in fs], 0); M = np.mean([np.load(x)["map"].astype(np.float32) for x in fs], 0); P.append((S, M))
    print(f"{f} x{len(fs)}: T1 {U.c1_spec(E, S, va['spec']):.3f} T2 {U.c1_map(E, M, va['map']):.3f}")
if len(P) > 1:
    for w in ([ws] if ws else [[1.0] * len(P)] + ([[a, 1 - a] for a in (0.2, 0.3, 0.4)] if len(P) == 2 else [])):
        w = np.asarray(w) / np.sum(w); S = sum(wi * p[0] for wi, p in zip(w, P)); M = sum(wi * p[1] for wi, p in zip(w, P))
        print(f"pool w={np.round(w, 2).tolist()}: T1 {U.c1_spec(E, S, va['spec']):.3f} T2 {U.c1_map(E, M, va['map']):.3f}")
