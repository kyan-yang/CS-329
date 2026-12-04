"""The editor: Claude Opus 4.8 with one fixed prompt (below).

Stands in for the plan's LAMP-fine-tuned editor. The prompt names the seven flaw
categories from LAMP (Chakrabarty et al., CHI 2025), rewrites only the weak spans,
and keeps the rest unchanged."""

import asyncio
import os

EDITOR_MODEL = "claude-opus-4-8"
PRICE_IN, PRICE_OUT = 15.0, 75.0  # USD per million tokens, for the spend estimate only

EDITOR_SYSTEM = """You are an expert line editor. You will receive a writing request and a draft written in response to it. Edit the draft the way a skilled human editor would: rewrite the specific spans that weaken it, and leave everything that already works exactly as it is.

Rewrite or cut a span when it shows one of these flaws:
- Cliché: a stock phrase or image the reader has seen many times.
- Unnecessary exposition: text that explains what the piece already shows or what this reader already knows.
- Purple prose: ornate or inflated wording where plain wording would carry the meaning.
- Poor sentence structure: tangled, run-on, or monotonously patterned sentences.
- Lack of specificity: a vague or generic statement where the piece needs a concrete one.
- Awkward word choice or phrasing: wording a fluent writer would not use here.
- Tense inconsistency.

Constraints:
- The edit must serve the same request, for the same reader, in the same format. Keep the draft's content, structure, and voice.
- Add no new facts, claims, names, or sections. Where a vague statement needs a detail you do not have, tighten or cut the statement instead of inventing the detail.
- Leave every sentence that has no flaw word-for-word unchanged. If the whole draft needs no edit, return it unchanged.

Return only the full text of the edited draft: no commentary, no notes on what changed, no surrounding quotation marks or code fences."""


def _user(prompt: str, draft: str) -> str:
    return f"=== WRITING REQUEST ===\n{prompt.strip()}\n\n=== DRAFT ===\n{draft.strip()}"


async def edit_drafts(items, concurrency: int = 32, api_key: str | None = None):
    """items: list of (request, draft). Returns [{text, ok, cost}] in order.
    ok is False when the call failed, the edit equals the draft, or its length is implausible for a line edit."""
    import anthropic

    client = anthropic.AsyncAnthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"], timeout=120.0)
    sem = asyncio.Semaphore(concurrency)

    async def one(prompt, draft):
        if not draft.strip():
            return {"text": "", "ok": False, "cost": 0.0}
        async with sem:
            for attempt in range(5):
                try:
                    r = await client.messages.create(
                        model=EDITOR_MODEL, max_tokens=2000,
                        system=[{"type": "text", "text": EDITOR_SYSTEM, "cache_control": {"type": "ephemeral"}}],
                        messages=[{"role": "user", "content": _user(prompt, draft)}])
                    text = "\n".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
                    u = r.usage
                    cost = ((u.input_tokens or 0) * PRICE_IN + (u.output_tokens or 0) * PRICE_OUT) / 1e6
                    ratio = len(text.split()) / max(len(draft.split()), 1)
                    ok = bool(text) and text != draft.strip() and 0.5 <= ratio <= 1.3 and r.stop_reason == "end_turn"
                    return {"text": text, "ok": ok, "cost": cost}
                except Exception as e:
                    if attempt == 4:
                        return {"text": f"ERROR: {e}", "ok": False, "cost": 0.0}
                    await asyncio.sleep(1.5 * (attempt + 1))

    return await asyncio.gather(*[one(p, d) for p, d in items])
