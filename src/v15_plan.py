"""v15: the freeze plan (which stored models are scored in the FINAL).  Edit here, then
    python src/v15_plan.py && python src/v15_freeze.py results_v15/freeze_plan.json [--check]
Roles: best = the cell's frozen model (best VAL1k / VAL1k4); runner = runner-up with a different idea or a lower budget;
baseline = the paper's network at the same budget (3 nets at a cell's final rung; fewer on lower rungs, see desc)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v15_common as U

H = lambda n: list(range(n))
P = []
# ---------------------------------------------------------------- 2-seed
P += [["BR_R6k", 2, ["T1", "T2"], "best", "R6k", "bridge", dict(tag="BR", runs=["W_s0", "L1_s0"], heads=H(8), knn=None)],
      ["BRknn_R6k", 2, ["T1", "T2"], "runner", "R6k", "bridge", dict(tag="BR", runs=["W_s0", "L1_s0"], heads=H(8), knn="knn/knn2_R6k_BR.json")],
      ["P2_T1_R6k", 2, ["T1"], "baseline", "R6k", "paper", dict(task="T1", nets=H(3))],
      ["P2_T2_R6k", 2, ["T2"], "baseline", "R6k", "paper", dict(task="T2", nets=H(3))],
      ["T3pool_R12k", 2, ["T3"], "best", "R12k", "pool", dict(task="T3", parts=[["E2_T3_R12k_tok2", H(4)], ["E2_T3_R12k_base", H(4)]])],
      ["T3tok2_R12k", 2, ["T3"], "runner", "R12k", "tasks", dict(task="T3", fam="E2_T3_R12k_tok2", heads=H(4))],
      ["T3pool_R6k", 2, ["T3"], "runner", "R6k", "pool", dict(task="T3", parts=[["E2_T3_R6k_tok2", H(2)], ["E2_T3_R6k_base", H(4)]])],
      ["P2_T3_R12k", 2, ["T3"], "baseline", "R12k", "paper", dict(task="T3", nets=H(3))],
      ["P2_T3_R6k", 2, ["T3"], "baseline", "R6k", "paper", dict(task="T3", nets=H(1))],
      ["T4cnn_R12k", 2, ["T4"], "best", "R12k", "tasks", dict(task="T4", fam="E2_T4_R12k_cnn", heads=H(2))],
      ["T4cnn_R6k", 2, ["T4"], "runner", "R6k", "tasks", dict(task="T4", fam="E2_T4_R6k_cnn", heads=H(2))],
      ["P2_T4_R12k", 2, ["T4"], "baseline", "R12k", "paper", dict(task="T4", nets=H(3))],
      ["P2_T4_R6k", 2, ["T4"], "baseline", "R6k", "paper", dict(task="T4", nets=H(1))],
      ["T56cnn_R12k", 2, ["T5", "T6"], "best", "R12k", "tasks", dict(task="T56", fam="E2_T56_R12k_cnn", heads=H(2)), "diff"],
      ["T56cnn_R6k", 2, ["T5", "T6"], "runner", "R6k", "tasks", dict(task="T56", fam="E2_T56_R6k_cnn", heads=H(2)), "diff"],
      ["T6pool3_R6k", 2, ["T6"], "runner", "R6k", "pool", dict(task="T56", parts=[["E2_T56_R6k_cnn", H(2)], ["E2_T56_R6k_row2", H(2)], ["E2_T56_R6k_c1", H(2)]]), "diff"],
      ["P2_T56_R12k", 2, ["T5", "T6"], "baseline", "R12k", "paper", dict(task="T56", nets=H(3)), "diff"],
      ["P2_T56_R6k", 2, ["T5", "T6"], "baseline", "R6k", "paper", dict(task="T56", nets=H(1)), "diff"]]
# ---------------------------------------------------------------- 4-seed
P += [["B4c_R28k", 4, ["T1", "T2"], "best", "R28k", "bridge", dict(tag="B4c", runs=["none"], heads=H(8), knn=None)],
      ["B4_R6k", 4, ["T1", "T2"], "runner", "R6k", "bridge", dict(tag="B4", runs=["P4a"], heads=H(8), knn=None)],
      ["B4n_R6k", 4, ["T1", "T2"], "runner", "R6k", "bridge", dict(tag="B4n", runs=["none"], heads=H(4), knn=None)],
      ["P4_T1_R28k", 4, ["T1"], "baseline", "R28k", "paper", dict(task="T1", nets=H(3))],
      ["P4_T2_R28k", 4, ["T2"], "baseline", "R28k", "paper", dict(task="T2", nets=H(3))],
      ["P4_T1_R6k", 4, ["T1"], "baseline", "R6k", "paper", dict(task="T1", nets=H(1))],
      ["E4_T3tok2_R12k", 4, ["T3"], "best", "R12k", "tasks", dict(task="T3", fam="E4_T3_R12k_tok2", heads=H(4))],
      ["E4_T3tok2_R6k", 4, ["T3"], "runner", "R6k", "tasks", dict(task="T3", fam="E4_T3_R6k_tok2", heads=H(2))],
      ["P4_T3_R12k", 4, ["T3"], "baseline", "R12k", "paper", dict(task="T3", nets=H(3))],
      ["E4_T4cnn_R28k", 4, ["T4"], "best", "R28k", "tasks", dict(task="T4", fam="E4_T4_R28k_cnn", heads=H(2))],
      ["E4_T4cnn_R12k", 4, ["T4"], "runner", "R12k", "tasks", dict(task="T4", fam="E4_T4_R12k_cnn", heads=H(2))],
      ["E4_T4cnn_R6k", 4, ["T4"], "runner", "R6k", "tasks", dict(task="T4", fam="E4_T4_R6k_cnn", heads=H(2))],
      ["P4_T4_R28k", 4, ["T4"], "baseline", "R28k", "paper", dict(task="T4", nets=H(3))],
      ["P4_T4_R6k", 4, ["T4"], "baseline", "R6k", "paper", dict(task="T4", nets=H(1))],
      ["E4_T56cnn_R6k", 4, ["T5", "T6"], "best", "R6k", "tasks", dict(task="T56", fam="E4_T56_R6k_cnn", heads=H(4)), "diff"],
      ["P4_T56_R6k", 4, ["T5", "T6"], "baseline", "R6k", "paper", dict(task="T56", nets=H(3)), "diff"]]
json.dump(P, open(os.path.join(U.V15, "freeze_plan.json"), "w", encoding="utf-8"), indent=0)
print(len(P), "rows")
