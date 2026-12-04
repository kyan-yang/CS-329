"""Pull logs and outputs from the Modal volume, then measure how much the editor
changes each system's held-out outputs (the "share edited" column).

  python collect.py pull
  python collect.py editshare   # edits every held-out output once -> out/editshare.json
"""

import asyncio
import difflib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MODAL = "modal"
RUNS, ARMS = ["run1", "run2", "run1x"], ["standard", "anchored"]  # run1x = seed 0 continued for steps 9-16


def pull():
    for run in RUNS:
        for arm in ARMS:
            for remote, local in (("steps.jsonl", f"steps_{run}_{arm}.jsonl"), ("eval.json", f"{run}_{arm}_eval.json"),
                                  ("rollouts.jsonl", f"rollouts_{run}_{arm}.jsonl")):
                r = subprocess.run([MODAL, "volume", "get", "--force", "aplang-rl-vol",
                                    f"edit-anchoring/{run}/{arm}/{remote}", str(OUT / local)], capture_output=True, text=True)
                print(run, arm, remote, "ok" if r.returncode == 0 else "missing")


def editshare():
    sys.path.insert(0, str(HERE))
    from editor import edit_drafts
    from judges.client import load_anthropic_api_key

    systems = {"base": OUT / "base_eval.json"}
    for run in RUNS:
        for arm in ARMS:
            p = OUT / f"{run}_{arm}_eval.json"
            if p.exists():
                systems[f"{run}/{arm}"] = p
    p_nll = OUT / "run1_anchored_nll_eval.json"
    if p_nll.exists():
        systems["run1/anchored_nll"] = p_nll
    res = json.load(open(OUT / "editshare.json")) if (OUT / "editshare.json").exists() else {}
    for name, path in systems.items():
        if name in res:  # each system's outputs are edited once; reruns keep earlier measurements
            continue
        docs = [d for d in json.load(open(path)) if d["finished"] and d["text"].strip()]
        edits = asyncio.run(edit_drafts([(d["prompt"], d["text"]) for d in docs], api_key=load_anthropic_api_key()))
        shares = []
        for d, e in zip(docs, edits):
            if e["text"].startswith("ERROR"):
                continue
            shares.append(1 - difflib.SequenceMatcher(None, d["text"].split(), e["text"].split(), autojunk=False).ratio())
        res[name] = {"n": len(shares), "mean_share_changed": round(sum(shares) / max(len(shares), 1), 4),
                     "per_output": [round(s, 3) for s in shares], "cost_usd": round(sum(e["cost"] for e in edits), 2)}
        print(name, res[name]["n"], res[name]["mean_share_changed"])
    json.dump(res, open(OUT / "editshare.json", "w"), indent=1)


if __name__ == "__main__":
    {"pull": pull, "editshare": editshare}[sys.argv[1]]()
