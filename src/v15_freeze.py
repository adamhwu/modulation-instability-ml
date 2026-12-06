"""v15: write results_v15/frozen.json (the list scored ONCE in the FINAL) from a compact plan, check that every
stored network exists, and print the list as a markdown table for NOTES.  No data is read here.

    python src/v15_freeze.py results_v15/freeze_plan.json
Plan = list of rows: [id, exp, cells, role, budget, kind, spec, readout?]
  kind 'tasks'  spec {"task": "T3", "fam": "E2_T3_R12k_tok2", "heads": [0,1,2,3]}   -> names FAM_h{h}
  kind 'paper'  spec {"task": "T3", "nets": [0,1,2]}                                 -> names P{exp}_{task}_{budget}_s{s}
  kind 'bridge' spec {"tag": "BR", "runs": [...], "heads": [...], "knn": null}
  kind 'pool'   spec {"task": "T3", "parts": [[fam, heads], ...]}                    -> equal weight per family
"""
import os, sys, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v15_common as U

TD, PD, BD = (os.path.join(U.V15, d) for d in ("tasks", "paper", "bridge"))


def main():
    plan = json.load(open(sys.argv[1], encoding="utf-8")); ents, miss = [], []
    for row in plan:
        id_, exp, cells, role, budget, kind, sp = row[:7]; readout = row[7] if len(row) > 7 else None
        if kind == "tasks":
            names = [f"{sp['fam']}_h{h}" for h in sp["heads"]]; miss += [n for n in names if not os.path.exists(os.path.join(TD, n + ".pt"))]
            spec = dict(task=sp["task"], names=names); desc = f"{sp['fam']} ×{len(names)}"
        elif kind == "paper":
            names = [f"P{exp}_{sp['task']}_{budget}_s{s}" for s in sp["nets"]]; miss += [n for n in names if not os.path.exists(os.path.join(PD, n + ".pt"))]
            spec = dict(task=sp["task"], names=names); desc = f"paper network ×{len(names)}"
        elif kind == "bridge":
            for run in sp["runs"]:
                for h in sp["heads"]:
                    n = f"{sp['tag']}{exp}_{budget}__{run}__h{h}"
                    if not os.path.exists(os.path.join(BD, n + ".pt")):
                        miss.append(n)
            spec = dict(sp); desc = f"bridge {sp['tag']} ({len(sp['runs'])} physics × {len(sp['heads'])} heads)" + (" + k-NN" if sp.get("knn") else "")
            if sp.get("knn") and not os.path.exists(os.path.join(U.V15, sp["knn"])):
                miss.append(sp["knn"])
        elif kind == "pool":
            parts, ds = [], []
            for part in sp["parts"]:
                if isinstance(part, dict):                                   # bridge family: {tag, runs, heads, budget}
                    for run in part["runs"]:
                        for h in part["heads"]:
                            n = f"{part['tag']}{exp}_{part['budget']}__{run}__h{h}"
                            if not os.path.exists(os.path.join(BD, n + ".pt")):
                                miss.append(n)
                    parts.append(dict(kind="bridge", knn=None, **part)); ds.append(f"{part['tag']} {part['budget']} ({'physics' if part['runs'] != ['none'] else 'no physics'}) ×{len(part['runs']) * len(part['heads'])}")
                else:
                    fam, heads = part
                    names = [f"{fam}_h{h}" for h in heads]; miss += [n for n in names if not os.path.exists(os.path.join(TD, n + ".pt"))]
                    parts.append(dict(kind="tasks", task=sp["task"], names=names)); ds.append(f"{fam} ×{len(heads)}")
            spec = dict(parts=parts); desc = "pool: " + " + ".join(ds)
            if sp.get("weights"):
                spec["weights"] = sp["weights"]; desc += f" (weights {sp['weights']})"
        else:
            raise KeyError(kind)
        e = dict(id=id_, exp=exp, cells=cells, role=role, budget=budget, kind=kind, spec=spec, desc=desc)
        if readout:
            e["readout"] = readout
        ents.append(e)
    assert len({e["id"] for e in ents}) == len(ents), "duplicate ids"
    if miss:
        print("MISSING:", miss); sys.exit(1)
    out = os.path.join(U.V15, "frozen_check.json" if "--check" in sys.argv else "frozen.json")
    json.dump(dict(entries=ents), open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    sys.stdout.reconfigure(encoding="utf-8")
    print("| id | exp | cells | role | budget | model |\n|---|---|---|---|---|---|")
    for e in ents:
        print(f"| {e['id']} | {e['exp']}-seed | {', '.join(e['cells'])} | {e['role']} | {e['budget']} | {e['desc']} |")
    print(f"\n{len(ents)} entries -> {out}")


if __name__ == "__main__":
    main()
