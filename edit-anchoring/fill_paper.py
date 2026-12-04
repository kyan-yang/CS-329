"""Writes manuscript/votes_table.tex and the vote macros in manuscript/results.tex from the unblinded reports.

  python fill_paper.py     # run after `python blind.py report NAME` for each set that was read
"""

import json
import re
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT, MS = HERE / "out", HERE / "manuscript"

SETS = [("editorcheck", "Editor check: edit vs.\\ starting-checkpoint draft", "edit"),
        ("contrast_seed0", "Primary contrast (seed 0, 8 steps): anchored vs.\\ standard", "anchored"),
        ("contrast_seed1", "Replication (seed 1, 8 steps): anchored vs.\\ standard", "anchored"),
        ("base_seed0", "Against the starting checkpoint (seed 0, 8 steps): anchored vs.\\ untrained", "anchored"),
        ("contrast_seed0_16", "Exploratory (seed 0, 16 steps): anchored vs.\\ standard", "anchored")]


def pval(k, n):  # one-sided exact binomial against 1/2
    return sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n if n else 1.0


rows, macros = [], {}
for name, label, first in SETS:
    p = OUT / f"{name}_report.json"
    if not p.exists():
        continue
    r = json.load(open(p))
    w = r["wins"]
    k, ties = w.get(first, 0), w.get("tie", 0)
    decided = sum(v for l, v in w.items() if l != "tie")
    ci = r.get(f"{first}_share_of_decided", [k, decided, 0.0, 1.0])
    rows.append(f"{label} & {k} & {decided - k} & {ties} & {r['n_pairs'] - r['n_voted']} & [{ci[2]:.2f}, {ci[3]:.2f}] \\\\")
    if name == "contrast_seed1":
        macros.update(RepWins=str(k), RepLosses=str(decided-k), RepCI=f"[{ci[2]:.2f}, {ci[3]:.2f}]")
    if name == "contrast_seed0":
        macros.update(AnchoredWins=str(k), StandardWins=str(decided - k), ContrastCI=f"[{ci[2]:.2f}, {ci[3]:.2f}]",
                      ContrastP=f"{pval(k, decided):.2f}", ContrastTies=str(ties), ContrastDecided=str(decided),
                      ContrastUnread=str(r["n_pairs"] - r["n_voted"]))
    macros["Shorter" + {"editorcheck": "EC", "contrast_seed0": "Primary", "contrast_seed1": "Rep", "base_seed0": "Base", "contrast_seed0_16": "Long"}[name]] = f"{r['chose_shorter'][0]} of {r['chose_shorter'][1]}"
    print(name, w, "decided", decided, "CI", ci[2:], "p", round(pval(k, decided), 3))
head = "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nComparison & First & Second & Tie & Unread & 95\\% interval \\\\\n\\midrule\n"
open(MS / "votes_table.tex", "w").write(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
s = open(MS / "results.tex").read()
for k, v in macros.items():
    pat = re.compile(r"\\newcommand\{\\" + k + r"\}\{[^\n]*?\}(?=\s*(%|\n))")
    line = "\\newcommand{\\" + k + "}{" + v + "}"
    s = pat.sub(lambda m: line, s) if pat.search(s) else s + line + "\n"
open(MS / "results.tex", "w").write(s)
