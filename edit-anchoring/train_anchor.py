"""Edit anchoring on Qwen3.5-9B. Standard arm: GRPO with a pairwise Claude judge.
Anchored arm: same, plus a DPO loss toward Claude Opus 4.8's line-edit of each rollout.

One B200 per arm. Per step: sample the rollouts, judge them, one gradient update.

  modal run train_anchor.py --mode smoke            # free check, run this first
  modal run --detach train_anchor.py --mode train   # both arms in parallel
"""

import json
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VERIFIED_IMAGE = "im-0rEYNxh87YVIBl48wA5xBt"  # vLLM/torch/peft/transformers/anthropic image verified on B200
HF_ID = "Qwen/Qwen3.5-9B"
MODEL_DIR = "/vol/models/Qwen3.5-9B"
OUT_ROOT = "/vol/edit-anchoring"

SYSTEM_PROMPT = (
    "You are a thoughtful, skilled writer. Before writing, consider who will read your text, "
    "what the writer is trying to accomplish, and the context and constraints of the request. "
    "Then write a single, complete, ready-to-use piece of writing that directly fulfills the request. "
    "Do not offer multiple options, meta-commentary, or preamble unless the user explicitly asks for them."
)


def _secret():
    if modal.is_local():
        sys.path.insert(0, str(HERE))
        from judges.client import load_anthropic_api_key

        return modal.Secret.from_dict({"ANTHROPIC_API_KEY": load_anthropic_api_key()})
    return modal.Secret.from_dict({})


image = (
    modal.Image.from_id(VERIFIED_IMAGE)
    .add_local_dir(str(HERE / "judges"), remote_path="/app/judges")
    .add_local_file(str(HERE / "editor.py"), remote_path="/app/editor.py")
)
app = modal.App("edit-anchoring")
vol = modal.Volume.from_name("aplang-rl-vol")


# ----------------------------------------------------------------------------- model helpers
def ensure_model():
    if not os.path.exists(os.path.join(MODEL_DIR, "config.json")):
        from huggingface_hub import snapshot_download

        snapshot_download(HF_ID, local_dir=MODEL_DIR, max_workers=16)
        vol.commit()


def load_policy(lora_rank: int, resume: str = ""):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    ensure_model()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map={"": 0})
    except Exception as e:  # multimodal checkpoints register under a different auto class
        print(f"AutoModelForCausalLM failed ({type(e).__name__}: {e}); trying AutoModelForImageTextToText", flush=True)
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map={"": 0})
    targets = [
        n for n, m in base.named_modules()
        if isinstance(m, torch.nn.Linear)
        and not any(k in n for k in ("vision", "visual", "audio"))
        and n.split(".")[-1] in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    ]
    print(f"LoRA targets: {len(targets)} linear layers, e.g. {targets[:2]}", flush=True)
    cfg = LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.0, bias="none",
                     task_type="CAUSAL_LM", target_modules=targets)
    if resume:  # continue from a saved adapter; the optimizer state is not saved, so AdamW restarts
        from peft import PeftModel

        vol.reload()
        model = PeftModel.from_pretrained(base, resume, is_trainable=True)
    else:
        model = get_peft_model(base, cfg)
    model.print_trainable_parameters()
    return tok, model


def prompt_ids(tok, user_prompt: str):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def eos_ids(tok):
    ids = {tok.eos_token_id}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.add(im_end)
    return [i for i in ids if i is not None]


def generate(tok, model, prompts_tok, n, max_new_tokens, temperature, top_p, seed):
    """Sample n completions per prompt. Returns per prompt a list of (completion_ids incl. EOS, finished)."""
    import torch

    torch.manual_seed(seed)
    model.eval()
    stops = eos_ids(tok)
    rows = [p for p in prompts_tok for _ in range(n)]
    L = max(len(r) for r in rows)
    pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (L - len(r)) + r for r in rows], device="cuda:0")
    mask = torch.tensor([[0] * (L - len(r)) + [1] * len(r) for r in rows], device="cuda:0")
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask, do_sample=True, temperature=temperature,
                             top_p=top_p, max_new_tokens=max_new_tokens, eos_token_id=stops,
                             pad_token_id=pad, use_cache=True)
    new = out[:, L:].tolist()
    res = []
    for row in new:
        cut, fin = len(row), False
        for k, t in enumerate(row):
            if t in stops:
                cut, fin = k + 1, True
                break
        res.append((row[:cut], fin))
    return [res[i * n:(i + 1) * n] for i in range(len(prompts_tok))]


def seq_logprobs(model, tok, p_ids, completions):
    """Summed log-probability of each completion given the prompt, plus token counts. Keeps grad if enabled."""
    import torch
    import torch.nn.functional as F

    seqs = [p_ids + c for c in completions]
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device="cuda:0")
    att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda:0")
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    P = len(p_ids)
    lp = F.log_softmax(logits[:, P - 1:-1, :].float(), dim=-1)
    tgt = ids[:, P:]
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    cmask = torch.tensor([[1.0] * len(c) + [0.0] * (L - P - len(c)) for c in completions], device="cuda:0")
    return (tok_lp * cmask).sum(1), cmask.sum(1)


def decode(tok, comp_ids):
    return tok.decode(comp_ids, skip_special_tokens=True).strip()


# ----------------------------------------------------------------------------- judge
async def judge_groups(prompts, drafts_by_group, seed):
    """Each rollout meets two random group-mates, judged both orders.
    Reward = mean of the two scores in [0, 1]."""
    import asyncio
    import random

    sys.path.insert(0, "/app")
    from judges.client import JudgeClient

    client = JudgeClient(model="claude-opus-5-5", effort="medium", concurrency=64, max_tokens=2000)
    rng = random.Random(seed)
    jobs, meta = [], []
    for g, (prompt, drafts) in enumerate(zip(prompts, drafts_by_group)):
        perm = list(range(len(drafts)))
        rng.shuffle(perm)
        for k in range(len(perm)):
            i, j = perm[k], perm[(k + 1) % len(perm)]
            jobs.append(client.judge_pair_bidirectional("holistic", prompt, drafts[i] or "(empty)", drafts[j] or "(empty)"))
            meta.append((g, i, j))
    outs = await asyncio.gather(*jobs)
    sums = [[0.0] * len(d) for d in drafts_by_group]
    cnts = [[0] * len(d) for d in drafts_by_group]
    bad = flips = 0
    for (g, i, j), o in zip(meta, outs):
        if str(o.get("raw_fwd", "")).startswith("ERROR") or str(o.get("raw_rev", "")).startswith("ERROR") \
                or o.get("w_fwd") is None or o.get("w_rev_mapped") is None:
            bad += 1
        flips += int(bool(o.get("flip")))
        s = o["score_a"]
        sums[g][i] += s; cnts[g][i] += 1
        sums[g][j] += 1.0 - s; cnts[g][j] += 1
    rewards = [[s / max(c, 1) for s, c in zip(ss, cc)] for ss, cc in zip(sums, cnts)]
    stats = {"judge_pairs": len(jobs), "judge_bad_pairs": bad, "judge_flips": flips,
             "judge_calls": client.n_calls, "judge_cost_usd": round(client.est_cost_usd(), 2)}
    return rewards, stats


# ----------------------------------------------------------------------------- remote functions
@app.function(image=image, gpu="B200", volumes={"/vol": vol}, timeout=1800, secrets=[_secret()])
def smoke(eval_prompts: list[dict], max_new_tokens: int = 640, lora_rank: int = 32):
    """No paid calls. Checks load, generation, and one synthetic GRPO + DPO update; returns base eval drafts."""
    import time

    import torch

    t0 = time.time()
    tok, model = load_policy(lora_rank)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    ptoks = [prompt_ids(tok, p["prompt"]) for p in eval_prompts]
    print("PROMPT TAIL:", repr(tok.decode(ptoks[0][-40:])), flush=True)
    t1 = time.time()
    with model.disable_adapter():
        base = generate(tok, model, ptoks, 1, max_new_tokens, 0.7, 0.8, seed=1234)
    print(f"base eval generation: {time.time() - t1:.0f}s", flush=True)
    drafts = [{"id": p["id"], "prompt": p["prompt"], "text": decode(tok, b[0][0]), "finished": b[0][1]}
              for p, b in zip(eval_prompts, base)]
    print("FIRST DRAFT:", drafts[0]["text"][:400], flush=True)
    # synthetic update on 2 prompts x 8 rollouts
    t2 = time.time()
    groups = generate(tok, model, ptoks[:2], 8, max_new_tokens, 1.0, 0.95, seed=7)
    t_gen = time.time() - t2
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    model.train()
    t3 = time.time()
    for p_ids, grp in zip(ptoks[:2], groups):
        comps = [c for c, _ in grp]
        lp, n = seq_logprobs(model, tok, p_ids, comps)
        adv = torch.linspace(-1, 1, len(comps), device="cuda:0")
        fake_edits = comps[1:] + comps[:1]
        with torch.no_grad(), model.disable_adapter():
            ref_o, _ = seq_logprobs(model, tok, p_ids, comps)
            ref_e, _ = seq_logprobs(model, tok, p_ids, fake_edits)
        lpe, _ = seq_logprobs(model, tok, p_ids, fake_edits)
        dpo = -torch.nn.functional.logsigmoid(0.1 * ((lpe - ref_e) - (lp - ref_o))).mean()
        loss = -(adv * lp).sum() / n.sum() + 0.05 * dpo
        loss.backward()
    gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    print(f"synthetic: gen 16 rollouts {t_gen:.0f}s, update {time.time() - t3:.0f}s, grad norm {float(gn):.3f}, "
          f"policy-ref gap at init {float((lp - ref_o).abs().max()):.4f}, peak mem {torch.cuda.max_memory_allocated() / 1e9:.0f} GB",
          flush=True)
    return {"drafts": drafts, "words": [len(d["text"].split()) for d in drafts]}


@app.function(image=image, gpu="B200", volumes={"/vol": vol}, timeout=3600, secrets=[_secret()])
def train_arm(arm: str, run: str, train_prompts: list[dict], eval_prompts: list[dict], steps: int = 10,
              B: int = 4, G: int = 8, lr: float = 1e-4, lora_rank: int = 32, beta: float = 0.1, lam: float = 0.05,
              max_new_tokens: int = 640, seed: int = 0, resume: str = "", start_step: int = 1, mu: float = 0.0):
    import asyncio
    import difflib
    import time

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/app")
    from editor import edit_drafts

    # anchored_nll is the pre-analysis plan's mitigation for likelihood displacement: DPO plus a
    # negative log-likelihood term on the edits, weighted by mu.
    assert arm in ("standard", "anchored", "anchored_nll")
    anch = arm != "standard"
    hp = {"mu": mu}
    out_dir = f"{OUT_ROOT}/{run}/{arm}"
    os.makedirs(out_dir, exist_ok=True)
    for stale in ("steps.jsonl", "rollouts.jsonl"):  # a fresh arm starts its logs at step 1
        if os.path.exists(f"{out_dir}/{stale}"):
            os.rename(f"{out_dir}/{stale}", f"{out_dir}/{stale}.crashed")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    tok, model = load_policy(lora_rank, resume)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    def grad_norm():
        return float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params if p.grad is not None)))

    for step in range(start_step, start_step + steps):
        t0 = time.time()
        batch = [train_prompts[((step - 1) * B + k) % len(train_prompts)] for k in range(B)]  # the pool is cycled
        ptoks = [prompt_ids(tok, p["prompt"]) for p in batch]
        groups = generate(tok, model, ptoks, G, max_new_tokens, 1.0, 0.95, seed=seed * 1000 + step)
        texts = [[decode(tok, c) for c, _ in grp] for grp in groups]
        t_gen = time.time() - t0

        async def paid():
            jt = judge_groups([p["prompt"] for p in batch], texts, seed=seed * 1000 + step)
            if anch:
                flat = [(p["prompt"], t) for p, ts in zip(batch, texts) for t in ts]
                return await asyncio.gather(jt, edit_drafts(flat))
            return await jt, None

        try:  # an API call that hangs must not stall the run
            (rewards, jstats), edits_flat = asyncio.run(asyncio.wait_for(paid(), timeout=240))
        except asyncio.TimeoutError:
            rec = {"step": step, "arm": arm, "skipped": "judge/editor calls timed out after 240 s"}
            print(json.dumps(rec), flush=True)
            with open(f"{out_dir}/steps.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            vol.commit()
            continue
        t_paid = time.time() - t0 - t_gen
        rec = {"step": step, "arm": arm, "t_gen": round(t_gen, 1), "t_paid": round(t_paid, 1), **jstats,
               "mean_words": sum(len(t.split()) for ts in texts for t in ts) / (B * G),
               "unfinished": sum(1 for grp in groups for _, f in grp if not f)}

        if jstats["judge_bad_pairs"] > 0.1 * jstats["judge_pairs"]:
            rec["skipped"] = "judge error rate above 10%"
        else:
            model.train()
            opt.zero_grad(set_to_none=True)
            total_tokens = sum(len(c) for grp in groups for c, _ in grp)
            # DPO pairs: finished rollouts whose edit passed the editor's filters
            edits = [[None] * G for _ in batch]
            if anch:
                for k, e in enumerate(edits_flat):
                    g, i = divmod(k, G)
                    if e["ok"] and groups[g][i][1]:
                        edits[g][i] = e["text"]
                rec["edit_ok"] = sum(1 for e in edits_flat if e["ok"])
                rec["edit_cost_usd"] = round(sum(e["cost"] for e in edits_flat), 2)
                rec["edit_change_frac"] = sum(
                    1 - difflib.SequenceMatcher(None, t.split(), e["text"].split()).ratio()
                    for ts, es in zip(texts, [edits_flat[g * G:(g + 1) * G] for g in range(B)])
                    for t, e in zip(ts, es) if e["ok"]) / max(rec["edit_ok"], 1)
            n_pairs = sum(1 for es in edits for e in es if e is not None)
            n_edit_tokens = sum(len(tok(e, add_special_tokens=False)["input_ids"]) + 1
                                for es in edits for e in es if e is not None) or 1
            eos = eos_ids(tok)[-1] if tok.convert_tokens_to_ids("<|im_end|>") in eos_ids(tok) else tok.eos_token_id
            eos = tok.convert_tokens_to_ids("<|im_end|>") if tok.convert_tokens_to_ids("<|im_end|>") in eos_ids(tok) else eos

            def accumulate(which, chunk=2):
                # accumulate a couple sequences at a time; same gradient, less peak memory
                agg = {"kl": 0.0, "lp_o_tok": 0.0, "lp_e_tok": 0.0, "dpo": 0.0, "margin": 0.0, "n_e_tok": 0}
                for p_ids, grp, rs, es in zip(ptoks, groups, rewards, edits):
                    comps = [c for c, _ in grp]
                    r = torch.tensor(rs, device="cuda:0")
                    adv = (r - r.mean()) / (r.std() + 1e-6) if float(r.std()) > 1e-6 else torch.zeros_like(r)
                    for c0 in range(0, len(comps), chunk):
                        ids = list(range(c0, min(c0 + chunk, len(comps))))
                        sub = [comps[i] for i in ids]
                        lp_o, n_o = seq_logprobs(model, tok, p_ids, sub)
                        with torch.no_grad(), model.disable_adapter():
                            ref_o, _ = seq_logprobs(model, tok, p_ids, sub)
                        loss = torch.zeros((), device="cuda:0")
                        if which in ("both", "grpo"):
                            loss = loss - (adv[ids] * lp_o).sum() / total_tokens
                        loc = [k for k, i in enumerate(ids) if es[i] is not None]
                        if loc and which in ("both", "dpo", "nll"):
                            e_ids = [tok(es[ids[k]], add_special_tokens=False)["input_ids"] + [eos] for k in loc]
                            lp_e, n_e = seq_logprobs(model, tok, p_ids, e_ids)
                            with torch.no_grad(), model.disable_adapter():
                                ref_e, _ = seq_logprobs(model, tok, p_ids, e_ids)
                            sel = torch.tensor(loc, device="cuda:0")
                            margin = beta * ((lp_e - ref_e) - (lp_o[sel] - ref_o[sel]))
                            dpo = -F.logsigmoid(margin).sum() / n_pairs
                            if which in ("both", "dpo"):
                                loss = loss + lam * dpo
                            if arm == "anchored_nll" and which in ("both", "nll"):
                                loss = loss - hp["mu"] * lp_e.sum() / n_edit_tokens
                            agg["dpo"] += float(dpo); agg["margin"] += float(margin.sum()) / n_pairs
                            agg["lp_e_tok"] += float(lp_e.sum()); agg["n_e_tok"] += int(n_e.sum())
                        if loss.requires_grad:
                            loss.backward()
                        agg["kl"] += float((lp_o - ref_o).sum()) / (B * G)
                        agg["lp_o_tok"] += float(lp_o.sum()) / total_tokens
                        del loss, lp_o
                return agg

            if step == 1 and anch and n_pairs:
                accumulate("grpo"); rec["gradnorm_grpo"] = grad_norm(); opt.zero_grad(set_to_none=True)
                accumulate("dpo"); rec["gradnorm_lam_dpo"] = grad_norm(); opt.zero_grad(set_to_none=True)
                if arm == "anchored_nll" and hp["mu"] <= 0:
                    # no pilot: weight the NLL term so its gradient norm equals the GRPO term's at step 1, then keep it fixed
                    hp["mu"] = 1.0
                    accumulate("nll"); g_nll = grad_norm(); opt.zero_grad(set_to_none=True)
                    hp["mu"] = rec["gradnorm_grpo"] / max(g_nll, 1e-8)
                    rec["gradnorm_nll_at_mu1"] = g_nll
            agg = accumulate("both")
            rec["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            rec["mu"] = hp["mu"]
            rec.update({"kl_est_nats_per_seq": agg["kl"], "logp_rollout_per_tok": agg["lp_o_tok"], "dpo_pairs": n_pairs})
            if n_pairs:
                rec.update({"dpo_loss": agg["dpo"], "dpo_margin": agg["margin"],
                            "logp_edit_per_tok": agg["lp_e_tok"] / max(agg["n_e_tok"], 1)})
        rec["t_step"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
        with open(f"{out_dir}/steps.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        with open(f"{out_dir}/rollouts.jsonl", "a") as f:
            for g, p in enumerate(batch):
                f.write(json.dumps({"step": step, "prompt": p["prompt"], "drafts": texts[g], "rewards": rewards[g],
                                    "edits": [e["text"] if e["ok"] else None for e in edits_flat[g * G:(g + 1) * G]]
                                    if edits_flat else None}) + "\n")
        vol.commit()

    # held-out outputs: one per eval prompt, same sampling settings and seed for every system
    ptoks = [prompt_ids(tok, p["prompt"]) for p in eval_prompts]
    outs = generate(tok, model, ptoks, 1, max_new_tokens, 0.7, 0.8, seed=1234)
    ev = [{"id": p["id"], "prompt": p["prompt"], "text": decode(tok, o[0][0]), "finished": o[0][1]}
          for p, o in zip(eval_prompts, outs)]
    with open(f"{out_dir}/eval.json", "w") as f:
        json.dump(ev, f)
    model.save_pretrained(f"{out_dir}/adapter")
    vol.commit()
    return ev


@app.function(image=image, gpu="B200", volumes={"/vol": vol}, timeout=1800)
def probe(pairs: list[dict], adapters: list[str], lora_rank: int = 32):
    """Log-probs of held-out (request, base draft, edit) triples under the base model
    and each trained adapter. Feeds the displacement check in the paper."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map={"": 0})
    eos = tok.convert_tokens_to_ids("<|im_end|>")

    def score(model):
        rows = []
        with torch.no_grad():
            for p in pairs:
                p_ids = prompt_ids(tok, p["prompt"])
                comps = [tok(p[k], add_special_tokens=False)["input_ids"] + [eos] for k in ("draft", "edit")]
                lp, n = seq_logprobs(model, tok, p_ids, comps)
                rows.append({"id": p["id"], "lp_draft": float(lp[0]), "n_draft": int(n[0]),
                             "lp_edit": float(lp[1]), "n_edit": int(n[1])})
        return rows

    out = {"reference": score(base)}
    for name in adapters:
        m = PeftModel.from_pretrained(base, f"{OUT_ROOT}/{name}/adapter")
        out[name] = score(m)
        base = m.unload()
    return out


@app.local_entrypoint()
def main(mode: str = "smoke", run: str = "run1", steps: int = 10, n_eval: int = 12, seed: int = 0,
         arms: str = "standard,anchored", resume_run: str = "", start_step: int = 1, adapters: str = ""):
    train_prompts = json.load(open(HERE / "prompts_train.json"))
    eval_prompts = json.load(open(HERE / "prompts_eval.json"))[:n_eval]
    if mode == "smoke":
        res = smoke.remote(eval_prompts)
        json.dump(res["drafts"], open(HERE / "out" / "base_eval.json", "w"), indent=1)
        print("words per base draft:", res["words"])
    elif mode == "probe":
        base = {d["id"]: d for d in json.load(open(HERE / "out" / "editorcheck_base.json"))}
        pairs = [{"id": e["id"], "prompt": e["prompt"], "draft": base[e["id"]]["text"], "edit": e["text"]}
                 for e in json.load(open(HERE / "out" / "editorcheck_edit.json"))]
        names = adapters.split(",") if adapters else [f"{r}/{arm}" for r in run.split(",") for arm in ("standard", "anchored")]
        json.dump(probe.remote(pairs, names), open(HERE / "out" / f"probe_{run.replace(',', '_')}.json", "w"), indent=1)
    elif mode == "train":
        calls = {arm: train_arm.spawn(arm, run, train_prompts, eval_prompts, steps=steps, seed=seed, start_step=start_step,
                                      resume=f"{OUT_ROOT}/{resume_run}/{arm}/adapter" if resume_run else "")
                 for arm in arms.split(",")}
        for arm, call in calls.items():
            print(arm, call.object_id, flush=True)
        for arm, call in calls.items():  # results also live on the volume, so a dropped client loses nothing
            json.dump(call.get(), open(HERE / "out" / f"{run}_{arm}_eval.json", "w"), indent=1)
