"""v7: evaluate the LAST training state of a run as its own entry (val only).

    python src/v7_last.py --run C2_s0 --as C2last_s0
For arms whose objective works against the val error (forced variance), the best-on-val state is the
starting state; the last state shows what the objective did.  Writes runs/<as>/final.json,
predictions.npz and checkpoints/<as>_best.pt so the final scoring and the analysis pick it up.
"""
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v5_common as C
import v7_common as C7
import train_v7 as T7
from v7_common import V7, CK7, DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--as", dest="new", required=True)
    a = ap.parse_args()
    out = os.path.join(V7, "runs", a.new); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.json")):
        print("already done"); return
    src = json.load(open(os.path.join(V7, "runs", a.run, "final.json"), encoding="utf-8"))
    ck = torch.load(os.path.join(CK7, f"{a.run}.pt"), map_location=DEV, weights_only=False)
    D = C.V5Data()
    va = D.torch("val_nb"); mean = D.train_mean("train")
    model = T7.build(src["args"], D); model.load_state_dict(ck["model"]); model.eval()
    groups = C7.build_groups(D, n_groups=6, n_max=24, n_min=24)
    pf = lambda sd, ix, shots, ns: C7.predict(model, sd, ix, shots, ns)
    met, (ps, pm) = C7.structure_metrics(pf, va, groups, mean, shots=1024, n_g=len(groups), n_m=24)
    np.savez_compressed(os.path.join(out, "predictions.npz"), val_spec=ps, val_map=pm.astype(np.float32))
    b = model.base
    with torch.no_grad():
        learned = dict(gP0=b.gP0().item(), noise_db=b.noise_db.item(), seed_db=b.seed_db.item(), pjit=b.pjit().item(), det_noise=torch.exp(b.log_det_noise).item(),
                       pool_w=torch.softmax(model.pool_logits, 0).cpu().numpy().tolist())
    fin = dict(src, name=a.new, arm=a.new.rsplit("_s", 1)[0], best_step=ck["state"]["step"], val_nb=met, learned=learned, last_state_of=a.run)
    torch.save(dict(model=ck["model"], args=src["args"]), os.path.join(CK7, f"{a.new}_best.pt"))
    C.jdump(fin, os.path.join(out, "final.json"))
    print(f"[{a.new}] last state of {a.run} (step {ck['state']['step']}): VAL spec {met['spec_rmse']:.4f} map {met['map_rmse']:.4f} skill {met['map_skill']:+.4f} "
          f"| case_std {met['case_std']:.4f} phase {met['phase_sens']:.4f} flip ratio {met['flip_ratio']:.2f} | noise {learned['noise_db']:.1f} dB seed {learned['seed_db']:.1f} dB", flush=True)


if __name__ == "__main__":
    main()
