"""Judge prompts. "holistic" is the one the runs used."""

FORMAT_RULE = """Compare Draft A and Draft B for the user's request below.
First state in 1-2 brief sentences the key concrete difference between Draft A and Draft B on this criterion ONLY.
Then output your verdict as strict JSON on the final line:
{"winner": "A" | "B" | "Tie"}

Rules:
- Judge ONLY the final user-facing drafts shown.
- Do NOT favor a draft merely for being longer, having more markdown headers/bullets, offering multiple unsolicited template options instead of one committed draft, or using ornate vocabulary or stock AI phrasing ("not X, but Y", "delve", "testament", melodramatic metaphors).
- Use "Tie" genuinely when neither draft is meaningfully better on this specific criterion."""

JUDGE_SYSTEMS = {
    "holistic": f"""You are an expert writing judge evaluating overall writing quality for a real human request.
Decide which draft is overall better written and more effective for the user's request and intended reader.

{FORMAT_RULE}""",
}


def build_pair_user_message(prompt: str, draft_a: str, draft_b: str) -> str:
    return (
        f"=== USER REQUEST ===\n{prompt.strip()}\n\n"
        f"=== DRAFT A ===\n{draft_a.strip()}\n\n"
        f"=== DRAFT B ===\n{draft_b.strip()}\n"
    )
