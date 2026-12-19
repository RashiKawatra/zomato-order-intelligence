"""LLM-as-judge: scores an answer on five dimensions (1-5) using prompts/judge_rubric.txt, or the overlap stub."""
import json
import re
from pathlib import Path

from src.llm import get_backend

RUBRIC = Path(__file__).resolve().parents[1] / "prompts" / "judge_rubric.txt"
DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def judge(question, answer, contexts, reference):
    """contexts: [(doc_id, text)]; reference: the policy text that should answer the question.
    Returns ({dim: {"score": int, "reason": str}}, used_fallback)."""
    be = get_backend()
    ctx = "\n".join(f"{d}: {t}" for d, t in contexts)
    prompt = (RUBRIC.read_text(encoding="utf-8").replace("{question}", question).replace("{answer}", answer)
              .replace("{context}", ctx).replace("{reference}", reference))
    raw = be.judge_json(prompt, question, answer, contexts, reference)
    try:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        out = json.loads(m.group(0))
        assert all(1 <= int(out[d]["score"]) <= 5 for d in DIMS)
        return {d: {"score": int(out[d]["score"]), "reason": str(out[d].get("reason", ""))} for d in DIMS}, False
    except Exception:                                    # model produced no valid JSON -> deterministic overlap scorer
        from src.llm import StubBackend
        return json.loads(StubBackend().judge_json(prompt, question, answer, contexts, reference)), True
