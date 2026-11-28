"""v8: does shot-to-shot timing jitter of the time-stretch (DFT) trace explain the measured maps?
A sideways shift d of the whole trace changes pixel i by -s'_i d, adding the rank-one term
t^2 u_i u_j to the (relative) covariance, u = d ln s / d pixel computed from the MEASURED mean
spectrum of the same case.  Prediction with one global parameter t (in pixels):
    r_ij = (mu_ij + t^2 u_i u_j) / sqrt((1 + t^2 u_i^2)(1 + t^2 u_j^2)),   mu = train-mean correlation.
Scored like every model: pattern correlation of (map - train mean) with the measurement, off-diagonal.
Data only (usable pool: non-band, not test, not band set)."""
import os, sys, json, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
from v8_common import V8, OFF

D = C.V5Data()
mu = np.asarray(D.train_mean("train")["map"], dtype=np.float64); mur = 2 * mu - 1
rows = C8.usable_pool(D); rng = np.random.default_rng(1)
pick = np.sort(rng.choice(rows, 3000, replace=False))
S = np.asarray(D.pool["spec"][pick], dtype=np.float64); Rm = np.asarray(D.pool["r"][pick], dtype=np.float64)
X = (Rm - mur)[:, OFF] / 2                                   # anomaly in (r+1)/2 units
print("cases", len(pick), "| spectrum range", S.min().round(3), S.max().round(3))
out = {}
for s0 in (0.01, 0.03, 0.1):
    u = np.gradient(S, axis=1) / (S + s0)
    for t in (0.5, 1.0, 2.0, 4.0, 8.0):
        num = mur[None] + t ** 2 * u[:, :, None] * u[:, None, :]
        den = np.sqrt((1 + t ** 2 * u ** 2)[:, :, None] * (1 + t ** 2 * u ** 2)[:, None, :])
        P = ((num / den) - mur[None])[:, OFF] / 2
        c = C8.pcorr(P, X); a = math.sqrt((P ** 2).sum() / (X ** 2).sum())
        out[f"{s0}|{t}"] = dict(s0=s0, t=t, corr=c, size=a, skill=2 * a * c - a * a)
        print(f"floor {s0:.2f}  jitter t = {t:4.1f} px : pattern corr {c:+.3f}  size {a:.2f}  off-diagonal skill {2 * a * c - a * a:+.3f}")
# model-free check: correlation of the anomaly with the raw outer product of the log-slope
u = np.gradient(S, axis=1) / (S + 0.03)
Q = (u[:, :, None] * u[:, None, :])[:, OFF]
print("corr(anomaly, u_i u_j) pooled:", round(C8.pcorr(Q - Q.mean(), X), 3), "| per-case median:", round(float(np.median([C8.pcorr(Q[k] - Q[k].mean(), X[k]) for k in range(len(X))])), 3))
d = np.gradient(S, axis=1); Q = (d[:, :, None] * d[:, None, :])[:, OFF]
print("corr(anomaly, s'_i s'_j) pooled:", round(C8.pcorr(Q - Q.mean(), X), 3))
Q = (S[:, :, None] * S[:, None, :])[:, OFF]
print("corr(anomaly, s_i s_j) pooled:", round(C8.pcorr(Q - Q.mean(1, keepdims=True), X), 3))
C.jdump(out, os.path.join(V8, "jitter_test.json"))
