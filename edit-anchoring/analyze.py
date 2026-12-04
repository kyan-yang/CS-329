"""Regenerates out/summary.json (every number in the paper's Results) and the figure
from the saved logs and votes.

  python analyze.py

Reads (all under out/): steps_*.jsonl, *_eval.json, base_eval.json, editshare.json,
probe.json, *_report.json (blind votes).
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RUNS, ARMS = ["run1", "run2"], ["standard", "anchored"]


def load_steps(run, arm):
    rows = []
    for name in ([run, "run1x"] if run == "run1" else [run]):  # run1x continues seed 0 for steps 9-16
        f = OUT / f"steps_{name}_{arm}.jsonl"
        if f.exists():
            rows += [json.loads(l) for l in open(f)]
    return rows


def words(path):
    d = json.load(open(path))
    return sum(len(x["text"].split()) for x in d) / len(d)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S = {"training": {}, "heldout_words": {}, "votes": {}}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    colors = {"standard": "#3b6fb6", "anchored": "#c2571a"}
    for run in RUNS:
        for arm in ARMS:
            st = load_steps(run, arm)
            if not st:
                continue
            done = [r for r in st if "skipped" not in r]
            S["training"][f"{run}/{arm}"] = {
                "steps": len(done), "skipped": len(st) - len(done),
                "final_kl_est": done[-1]["kl_est_nats_per_seq"],
                "judge_pairs": sum(r["judge_pairs"] for r in st),
                "judge_bad_pairs": sum(r["judge_bad_pairs"] for r in st),
                "judge_flips": sum(r["judge_flips"] for r in st),
                "unfinished_rollouts": sum(r["unfinished"] for r in st),
                "judge_cost_usd": round(sum(r["judge_cost_usd"] for r in st), 2),
                "edit_cost_usd": round(sum(r.get("edit_cost_usd", 0) for r in st), 2),
                "dpo_loss_first_last": [done[0].get("dpo_loss"), done[-1].get("dpo_loss")],
                "steps_skipped_detail": [r["step"] for r in st if "skipped" in r],
                "gradnorm_grpo_step1": st[0].get("gradnorm_grpo"), "gradnorm_lam_dpo_step1": st[0].get("gradnorm_lam_dpo"),
            }
            ls = "-" if run == "run1" else "--"
            x = [r["step"] for r in done]
            ax[0].plot(x, [r["kl_est_nats_per_seq"] for r in done], ls, color=colors[arm], label=f"{arm}, seed {RUNS.index(run)}")
            ax[1].plot(x, [r["mean_words"] for r in done], ls, color=colors[arm])
            if arm == "anchored":
                ax[2].plot(x, [r.get("dpo_loss") for r in done], ls, color=colors[arm])
            for name in ([run, "run1x"] if run == "run1" else [run]):
                p = OUT / f"{name}_{arm}_eval.json"
                if p.exists():
                    S["heldout_words"][f"{name}/{arm}"] = round(words(p), 1)
            if run == "run1":
                e8 = [r for r in done if r["step"] == 8]
                if e8:
                    S["training"][f"{run}/{arm}"]["kl_est_step8"] = e8[0]["kl_est_nats_per_seq"]
    S["heldout_words"]["base"] = round(words(OUT / "base_eval.json"), 1)
    ax[0].set_title("KL estimate from start (nats per rollout)"); ax[1].set_title("Mean rollout length (words)")
    ax[2].set_title("DPO loss (anchored arm)")
    for a in ax:
        a.set_xlabel("step"); a.grid(alpha=.3); a.set_xticks(range(2, 17, 2))
    ax[2].axhline(0.6931, color="#888", lw=.8, ls=":")
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    (HERE / "manuscript" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(HERE / "manuscript" / "figures" / "training_diagnostics.pdf")

    for name in ("editorcheck", "contrast_seed0", "contrast_seed1", "contrast_seed0_16"):
        p = OUT / f"{name}_report.json"
        if p.exists():
            r = json.load(open(p)); r.pop("rows", None); S["votes"][name] = r
    p = OUT / "probe.json"
    if p.exists():
        pr = json.load(open(p)); ref = {r["id"]: r for r in pr["reference"]}
        S["probe"] = {}
        for k, rows in pr.items():
            if k == "reference":
                continue
            # change in per-token log-probability from the starting checkpoint, for held-out drafts and their edits
            dd = sum((r["lp_draft"] - ref[r["id"]]["lp_draft"]) / r["n_draft"] for r in rows) / len(rows)
            de = sum((r["lp_edit"] - ref[r["id"]]["lp_edit"]) / r["n_edit"] for r in rows) / len(rows)
            pref = sum(((r["lp_edit"] - ref[r["id"]]["lp_edit"]) - (r["lp_draft"] - ref[r["id"]]["lp_draft"])) > 0 for r in rows)
            S["probe"][k] = {"d_logp_per_tok_draft": round(dd, 4), "d_logp_per_tok_edit": round(de, 4),
                             "pairs_where_edit_gained_more": [pref, len(rows)]}
    p = OUT / "editshare.json"
    if p.exists():
        S["editshare"] = json.load(open(p))
    json.dump(S, open(OUT / "summary.json", "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
