"""v7 S2 decision: carry forward the best S2 arm by val map skill (70 non-band val cases, 1,024 shots)
if it beats the control (A) by >= 0.005, otherwise (A).  Writes results_v7/s2_winner.json.
A candidate whose val spectrum is worse than the train-mean predictor (spec skill < 0) is not eligible.
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v7_common import V7

ARMS = ("A", "W", "B", "C", "D", "N", "N2", "C2")


def main():
    out = os.path.join(V7, "s2_winner.json")
    rows = {}
    for a in ARMS:
        f = os.path.join(V7, "runs", f"{a}_s0", "final.json")
        if os.path.exists(f):
            m = json.load(open(f, encoding="utf-8"))["val_nb"]
            rows[a] = dict(map_skill=m["map_skill"], spec_skill=m["spec_skill"], map_rmse=m["map_rmse"], spec_rmse=m["spec_rmse"],
                           case_std=m["case_std"], phase_sens=m["phase_sens"])
    if "A" not in rows:
        raise SystemExit("control (A) has not finished")
    elig = {a: r for a, r in rows.items() if a != "A" and r["spec_skill"] >= 0}
    best = max(elig, key=lambda a: elig[a]["map_skill"]) if elig else "A"
    gain = rows[best]["map_skill"] - rows["A"]["map_skill"]
    win = best if gain >= 0.005 else "A"
    rec = dict(arm=win, run=f"{win}_s0", best_candidate=best, gain_over_A=gain, threshold=0.005, rows=rows,
               ineligible=[a for a in rows if a != "A" and a not in elig], decided=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    if not os.path.exists(os.path.join(V7, "runs", f"{win}_s1", "final.json")):      # second seed of the winner, after E and F
        with open(os.path.join(V7, "queue", f"033_{win}_s1.cmd"), "w", encoding="utf-8") as fq:
            fq.write(f"python src/train_v7.py --name {win}_s1 --arm {win} --seed 1" + chr(10))
    for a, r in rows.items():
        print(f"{a}: val map skill {r['map_skill']:+.4f} spec skill {r['spec_skill']:+.4f} map {r['map_rmse']:.4f} spec {r['spec_rmse']:.4f} case_std {r['case_std']:.4f} phase {r['phase_sens']:.4f}")
    print(f"S2 winner: {win} (best candidate {best}, gain over A {gain:+.4f}, threshold 0.005)", flush=True)


if __name__ == "__main__":
    main()
