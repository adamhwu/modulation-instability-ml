"""v14 report: final.json (or final_dry.json) -> results_v14/final/tables.md.

    python src/v14_report.py [--dry]
"""
import os, sys, json, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v14_common as W

FD = os.path.join(W.V14, "final")
TASKS = ("T1", "T2", "T3", "T4", "T5", "T6")
TNAME = dict(T1="Seeds → spectrum", T2="Seeds → map", T3="Spectrum → map", T4="Map → spectrum", T5="Map → wavelengths", T6="Map → phase (÷360°)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    F = json.load(open(os.path.join(FD, "final_dry.json" if a.dry else "final.json"), encoding="utf-8"))
    R = F["results"]
    L = [f"# v14 final tables ({'DRY: val sets' if a.dry else 'held-out'}; scored {F['time']}; C1 %, 95% bootstrap CI)", ""]
    if F["failed"]:
        L += [f"**Failed parts:** {F['failed']}", ""]
    for exp, parts, paper in ((2, ("val",) if a.dry else ("P3k", "band"), F["paper2"]), (4, ("val",) if a.dry else ("P3k4",), F["paper4"])):
        for p in parts:
            L += [f"## {exp}-seed, {p}", "", "| task | paper | model | C1 % | 95% CI | n | notes |", "|---|---|---|---|---|---|---|"]
            for t in TASKS:
                rows = sorted([(k.split("|")[2], v) for k, v in R.items() if k.startswith(f"E{exp}|{t}|") and k.endswith("|" + p)],
                              key=lambda kv: (("_ens" not in kv[0] and not kv[0].startswith(("BR", "L1"))), kv[1]["C1"]))
                for i, (m, v) in enumerate(rows):
                    note = []
                    if "readout" in v and v["readout"]:
                        note.append(f"readout {v['readout']}")
                    if "PMabs" in v:
                        note.append(f"{v['PMabs']:.0f} pm")
                    if "DEGabs" in v:
                        note.append(f"{v['DEGabs']:.1f}°")
                    if "C1_180" in v:
                        note.append(f"÷180°: {100 * v['C1_180']:.2f}")
                    L.append(f"| {TNAME[t] if i == 0 else ''} | {paper[t] if i == 0 else ''} | {m} | {v['C1']:.2f} | {v['ci'][0]:.2f}–{v['ci'][1]:.2f} | {v['n']} | {'; '.join(note)} |")
            L.append("")
    L += ["## Paired differences (C1 percentage points; model − data-matched paper network; 95% CI)", ""]
    for k, v in sorted(F["paired"].items()):
        L.append(f"- {k}: {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")
    out = os.path.join(FD, "tables_dry.md" if a.dry else "tables.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
