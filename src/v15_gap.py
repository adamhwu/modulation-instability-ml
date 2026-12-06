"""v15 gap table: every stored VAL1k / VAL1k4 ensemble result per cell vs the paper's number and the same-budget baseline.

    python src/v15_gap.py [--md]        (CPU, reads json only)
"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v15_common as U


def collect():
    rows = []      # (exp, cell, kind, model, budget, n_train, val)
    for f in glob.glob(os.path.join(U.V15, "paper", "*_ens.json")):
        j = json.load(open(f, encoding="utf-8")); v = j["val"]
        cells = {"T5": v["T5"], "T6": v["T6"]} if j["task"] == "T56" else {j["task"]: v["C1"]}
        for c, x in cells.items():
            rows.append((j["exp"], c, "baseline", f"paper-net x{j['n_nets']}", j["budget"], U.BUDGET[j["budget"]], x))
    for f in glob.glob(os.path.join(U.V15, "tasks", "*_ens.json")):
        j = json.load(open(f, encoding="utf-8")); a, v = j["a"], j["val"]
        if a["tag"].startswith("smk"):
            continue
        cells = {"T5": v["T5"], "T6": v["T6"]} if a["task"] == "T56" else {a["task"]: v["C1"]}
        for c, x in cells.items():
            rows.append((a["exp"], c, "ours", f"{a['tag']} ({a['arch']}, x{j['n_heads']})", a["budget"], a.get("n_train") or U.BUDGET[a["budget"]], x))
    for f in glob.glob(os.path.join(U.V15, "bridge", "*_ens.json")):
        j = json.load(open(f, encoding="utf-8")); a, v = j["a"], j["val"]
        if a["tag"].startswith("SMK"):
            continue
        for c in ("T1", "T2"):
            rows.append((a["exp"], c, "ours", f"{a['tag']} bridge[{','.join(a['runs'])}] x{v['n']}", a["budget"], U.BUDGET[a["budget"]], v[c]))
    for f in glob.glob(os.path.join(U.V15, "knn", "knn*.json")):
        j = json.load(open(f, encoding="utf-8")); a = j["a"]
        for c in ("T1", "T2"):
            rows.append((a["exp"], c, "ours", f"{a['base']} + k-NN head", a["budget"], U.BUDGET[a["budget"]], j["knn_val"][c]))
    for f in glob.glob(os.path.join(U.V15, "extra", "*.json")):          # other approaches write {exp, cell, model, budget, n_train, val}
        j = json.load(open(f, encoding="utf-8"))
        for r in (j if isinstance(j, list) else [j]):
            rows.append((r["exp"], r["cell"], "ours", r["model"], r["budget"], r.get("n_train") or U.BUDGET[r["budget"]], r["val"]))
    return rows


def table(rows):
    L = []
    for exp in (2, 4):
        L += [f"### {exp}-seed (VAL1k{'4' if exp == 4 else ''}, C1 %)", "", "| cell | paper | model | budget | n train | VAL C1 | vs paper |", "|---|---|---|---|---|---|---|"]
        for c in U.CELLS:
            p = U.PAPER[exp][c]
            rr = sorted([r for r in rows if r[0] == exp and r[1] == c], key=lambda r: (r[2] != "baseline", r[5], r[6]))
            for i, r in enumerate(rr):
                L.append(f"| {c if i == 0 else ''} | {p if i == 0 else ''} | {'**baseline** ' if r[2] == 'baseline' else ''}{r[3]} | {r[4]} | {r[5]} | {r[6]:.2f} | {100 * (r[6] / p - 1):+.0f}% |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    t = table(collect())
    print(t)
    if "--md" in sys.argv:
        open(os.path.join(U.V15, "gap_table.md"), "w", encoding="utf-8").write(t + "\n")
