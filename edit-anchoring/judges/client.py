"""Pairwise judge calls, both orders per pair, with retries and a cost tally."""

import asyncio
import os
import re
from dataclasses import dataclass, field
import anthropic
from .prompts import JUDGE_SYSTEMS, build_pair_user_message


# Approximate USD per 1M tokens (input / output) for spend tracking
MODEL_PRICING = {
    "claude-haiku-5-5": (1.0, 5.0),
    "claude-sonnet-5-5": (3.0, 15.0),
    "claude-opus-5-5": (15.0, 75.0),
}


def load_anthropic_api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CS329_ANTHROPIC_KEY")
    if not key:
        raise RuntimeError("set ANTHROPIC_API_KEY (or CS329_ANTHROPIC_KEY)")
    return key


def parse_winner(text: str) -> str | None:
    matches = re.findall(r'\{\s*"winner"\s*:\s*"(A|B|Tie)"\s*\}', text, flags=re.I)
    if matches:
        w = matches[-1].upper()
        return "Tie" if w == "TIE" else w
    m = re.search(r'"winner"\s*:\s*"(A|B|Tie)"', text, flags=re.I)
    if m:
        w = m.group(1).upper()
        return "Tie" if w == "TIE" else w
    return None


@dataclass
class JudgeClient:
    model: str = "claude-opus-5-5"
    effort: str | None = "medium"
    concurrency: int = 40
    max_tokens: int = 2500
    api_key: str | None = None
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_create_tokens: int = 0
    output_tokens: int = 0
    n_calls: int = 0
    n_errors: int = 0
    _client: anthropic.AsyncAnthropic = field(init=False, repr=False)
    _sem: asyncio.Semaphore = field(init=False, repr=False)

    def __post_init__(self):
        key = self.api_key or load_anthropic_api_key()
        self._client = anthropic.AsyncAnthropic(api_key=key, timeout=120.0)
        self._sem = asyncio.Semaphore(self.concurrency)

    def est_cost_usd(self) -> float:
        pin, pout = MODEL_PRICING.get(self.model, (15.0, 75.0))
        cost_in = (
            self.input_tokens * pin
            + self.cache_create_tokens * pin * 1.25
            + self.cache_read_tokens * pin * 0.10
        ) / 1e6
        cost_out = self.output_tokens * pout / 1e6
        return cost_in + cost_out

    async def judge_one_direction(
        self,
        judge_name: str,
        prompt: str,
        draft_a: str,
        draft_b: str,
    ) -> dict:
        sys_prompt = JUDGE_SYSTEMS[judge_name]
        user_msg = build_pair_user_message(prompt, draft_a, draft_b)
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{
                "type": "text",
                "text": sys_prompt,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user_msg}],
        )
        if self.effort is not None and "opus" in self.model:
            kwargs["thinking"] = {"type": "adaptive"}
            kwargs["output_config"] = {"effort": self.effort}

        async with self._sem:
            for attempt in range(6):
                try:
                    resp = await self._client.messages.create(**kwargs)
                    u = resp.usage
                    self.input_tokens += getattr(u, "input_tokens", 0) or 0
                    self.cache_read_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
                    self.cache_create_tokens += getattr(u, "cache_creation_input_tokens", 0) or 0
                    self.output_tokens += getattr(u, "output_tokens", 0) or 0
                    self.n_calls += 1
                    text_parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
                    txt = "\n".join(text_parts).strip()
                    winner = parse_winner(txt)
                    return {"winner": winner, "raw": txt}
                except anthropic.RateLimitError:
                    await asyncio.sleep(min(15.0, 1.0 * (2 ** attempt)))
                except Exception as e:
                    if attempt == 5:
                        self.n_errors += 1
                        return {"winner": None, "raw": f"ERROR: {e}"}
                    await asyncio.sleep(min(10.0, 1.0 * (attempt + 1)))
        self.n_errors += 1
        return {"winner": None, "raw": "ERROR: exhausted retries"}

    async def judge_pair_bidirectional(
        self,
        judge_name: str,
        prompt: str,
        draft_a: str,
        draft_b: str,
    ) -> dict:
        fwd, rev = await asyncio.gather(
            self.judge_one_direction(judge_name, prompt, draft_a, draft_b),
            self.judge_one_direction(judge_name, prompt, draft_b, draft_a),
        )
        w1 = fwd["winner"]
        rev_map = {"A": "B", "B": "A", "Tie": "Tie", None: None}
        w2 = rev_map[rev["winner"]]

        if w1 is None or w2 is None:
            return {"score_a": 0.5, "consistent": False, "flip": False, "w_fwd": w1, "w_rev_mapped": w2, "raw_fwd": fwd["raw"], "raw_rev": rev["raw"]}

        if w1 == w2:
            score = 1.0 if w1 == "A" else (0.0 if w1 == "B" else 0.5)
            return {"score_a": score, "consistent": True, "flip": False, "w_fwd": w1, "w_rev_mapped": w2, "raw_fwd": fwd["raw"], "raw_rev": rev["raw"]}
        if {w1, w2} == {"A", "B"}:
            return {"score_a": 0.5, "consistent": False, "flip": True, "w_fwd": w1, "w_rev_mapped": w2, "raw_fwd": fwd["raw"], "raw_rev": rev["raw"]}
        score = 0.75 if "A" in (w1, w2) else 0.25
        return {"score_a": score, "consistent": False, "flip": False, "w_fwd": w1, "w_rev_mapped": w2, "raw_fwd": fwd["raw"], "raw_rev": rev["raw"]}
