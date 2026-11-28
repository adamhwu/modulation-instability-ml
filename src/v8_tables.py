"""v8: val table of the physics fine-tunes and the summary figure (evidence ladder)."""
import os, sys, json, math
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C, v8_common as C8
from v8_common import V8

D = C.V5Data(); va = D.arrays("val_nb")
mean = D.train_mean("train"); mu = np.asarray(mean["map"], dtype=np.float64); ms = np.asarray(mean["spec"], dtype=np.float64)
X, S = va["map"].astype(np.float64), va["spec"].astype(np.float64)
ref_mse = ((mu[None] - X) ** 2).mean()

def row(name, ps, pm, extra=""):
    ps, pm = np.asarray(ps, dtype=np.float64), np.asarray(pm, dtype=np.float64)
    d = C8.decomp(pm, X, mu)
    r = dict(name=name, spec=float(np.sqrt(((ps - S) ** 2).mean())), map=float(np.sqrt(((pm - X) ** 2).mean())), map_skill=float(1 - ((pm - X) ** 2).mean() / ref_mse), corr=d["corr"], size=d["size"],
             spec_corr=C8.pcorr(ps - ms, S - ms), slope_corr=C8.pcorr(np.gradient(ps - ms, axis=1), np.gradient(S - ms, axis=1)), extra=extra)
    print(f"{name:44s} spec {r['spec']:.4f} map {r['map']:.4f} skill {r['map_skill']:+.4f} | pattern corr {r['corr']:+.3f} size {r['size']:.2f} | spectrum corr {r['spec_corr']:.3f} slope {r['slope_corr']:.3f} {extra}")
    return r
rows = []
z = np.load(os.path.join(V8, "val_variants.npz"))
rows.append(row("BASE (v6 pooled)", z["base|+0|spec"], z["base|+0|map"]))
for n, lab in (("W_s0", "W: map loss x4 (v7)"), ("E_s0", "E: physical noise + line noise (v7)"), ("J_s0", "J: W + trace jitter"), ("JE_s0", "JE: E + trace jitter"), ("JS_s0", "JS: J + spectral-slope loss")):
    f = os.path.join(C8.ROOT, "results_v7", "runs", n, "predictions.npz")
    if not os.path.exists(f):
        continue
    p = np.load(f); ex = ""
    ck = torch.load(os.path.join(C8.ROOT, "results_v7", "checkpoints", f"{n}_best.pt"), map_location="cpu", weights_only=False)["model"]
    fin = json.load(open(os.path.join(C8.ROOT, "results_v7", "runs", n, "final.json"), encoding="utf-8"))
    if "jit_log" in ck:
        ex = f"| jitter {float(ck['jit_log'][0].exp()):.2f} px, stretch {float(ck['jit_log'][1].exp()):.2f} px"
    ex += f" | noise {fin['learned']['noise_db']:.1f} dB seed {fin['learned']['seed_db']:.1f} dB best step {fin['best_step']}"
    rows.append(row(lab, p["val_spec"], p["val_map"], ex))
for n, lab in (("plain_s0", "LLT (2,989 cases)"), ("meas_t2_s0", "LLT + jitter term, measured spectrum (diagnostic)")):
    f = os.path.join(V8, "llt_jit", f"{n}_val.npz")
    if os.path.exists(f):
        p = np.load(f); rows.append(row(lab, p["spec"], p["map"]))
C.jdump(rows, os.path.join(V8, "val_table.json"))
# ---- evidence ladder
sc = json.load(open(os.path.join(V8, "llt_scale.json"), encoding="utf-8")) if os.path.exists(os.path.join(V8, "llt_scale.json")) else {}
ce = json.load(open(os.path.join(V8, "step1_ceiling.json"), encoding="utf-8"))["bins"][0]["ceiling_corr"]
get = lambda nm: next((r["corr"] for r in rows if r["name"].startswith(nm)), None)
items = [("physics: BASE", get("BASE"), "p"), ("physics: best of 190 input / propagation settings", None, "p"), ("physics: J (trace jitter in the detector, fine-tuned)", get("J:"), "p"),
         ("physics: JE (jitter + physical noise)", get("JE:"), "p"), ("physics: JS (jitter + slope loss)", get("JS:"), "p"),
         ("jitter formula alone, physics spectrum", 0.175, "f"), ("jitter formula alone, LLT spectrum", 0.279, "f"), ("jitter formula alone, measured spectrum", 0.455, "f"),
         ("LLT, 2,989 training cases", get("LLT (2,989"), "l"), ("LLT + jitter term, measured spectrum", get("LLT + jitter"), "l"),
         ("LLT, 10,000 training cases", sc.get("plain_n10000", {}).get("pattern_corr"), "l"), ("LLT, 40,000 training cases", sc.get("plain_n40000", {}).get("pattern_corr"), "l")]
s1 = json.load(open(os.path.join(V8, "scan.json"), encoding="utf-8"))
ref = [v["corr"] for v in s1.values() if "corr" in v and v["setting"] == {"noise": 0.0}]
items[1] = (items[1][0] + " (no training)", max([v["corr"] for v in s1.values() if "corr" in v] + ref), "p")
items = [it for it in items if it[1] is not None]
col = dict(p="#3b6fb6", f="#c9772b", l="#9aa3af")
fig, ax = plt.subplots(figsize=(10, 0.42 * len(items) + 1.6))
y = np.arange(len(items))[::-1]
ax.barh(y, [it[1] for it in items], height=0.62, color=[col[it[2]] for it in items])
for yi, it in zip(y, items):
    ax.text(it[1] + 0.008, yi, f"{it[1]:.2f}", va="center", fontsize=8.5, color="#1f2430")
ax.axvline(ce, color="#b4472f", ls="--", lw=1.2); ax.text(ce - 0.008, len(items) - 0.35, f"ceiling for any seeds-to-map model: {ce:.2f}", color="#b4472f", fontsize=8.5, ha="right", va="top")
ax.set_ylim(-0.6, len(items) + 0.1); ax.set_xlim(0, 0.86)
ax.set_yticks(y); ax.set_yticklabels([it[0] for it in items], fontsize=8.5); ax.set_xlabel("match of the seed-specific map pattern with the measurement (70 val cases)", fontsize=8.5)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.tick_params(labelsize=8, colors="#6b7280"); ax.grid(axis="x", color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
ax.set_title("How much of the measured seed-specific map structure each model reproduces", fontsize=10.5, loc="left", color="#1f2430")
fig.tight_layout(); fig.savefig(os.path.join(V8, "evidence.png"), dpi=150); plt.close(fig)
