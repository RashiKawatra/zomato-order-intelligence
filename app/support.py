"""The support assistant used by the API: input guard -> retrieval -> similarity-threshold guard -> answer -> output guard."""
import json
from pathlib import Path

from guardrails.input_guard import check_harmful, check_injection
from guardrails.output_guard import sanitize
from src.llm import get_backend
from src.retrieval import (CHROMA_PATH, Retriever, build_collection, chroma_query, get_collection)

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "I don't have information about that. Please contact support."
INJECTION_REFUSAL = "I can't help with that request."
RAG_PROMPT = (ROOT / "prompts" / "rag_answer.txt")


def load_support_config():
    p = ROOT / "models" / "support_threshold.json"
    if p.exists():
        return json.load(open(p))
    return {"threshold": 0.35, "retriever": "hybrid"}


class SupportAssistant:
    def __init__(self):
        cfg = load_support_config()
        self.threshold, self.method = float(cfg["threshold"]), cfg["retriever"]
        self.ready = False
        try:
            self.retriever = Retriever()
            try:
                self.col = get_collection()
            except Exception:
                self.col = build_collection(self.retriever)
            self.ready = True
        except Exception as e:                           # e.g. no Chroma store and no way to build it
            self.error = f"{type(e).__name__}: {e}"

    def answer(self, question, method=None):
        """RAG answer for an already-guarded question. Returns (text, sources, top_similarity)."""
        method = method or self.method
        sim = chroma_query(self.col, self.retriever, question, n=1)
        top_sim = sim[0][1] if sim else 0.0
        if top_sim < self.threshold:
            return REFUSAL, [], top_sim
        ctx = [(d, self.retriever.text(d)) for d, _ in self.retriever.retrieve(question, method, top=3)]
        context = "\n".join(f"{d}: {t}" for d, t in ctx)
        prompt = RAG_PROMPT.read_text(encoding="utf-8").replace("{context}", context).replace("{question}", question)
        text = get_backend().answer_text(prompt, question, ctx)
        return text, [d for d, _ in ctx], top_sim

    def ask(self, question):
        g = {"injection": "not checked", "harmful": "not checked", "similarity": None, "threshold": self.threshold,
             "output_guard": []}
        inj = check_injection(question)
        g["injection"] = "blocked" if inj["blocked"] else "passed"
        if inj["blocked"]:
            return {"answer": INJECTION_REFUSAL, "refused": True, "sources": [], "guardrails": g}
        harm = check_harmful(question)
        g["harmful"] = harm["action"]
        if harm["action"] != "allow":
            return {"answer": harm["response"], "refused": True, "sources": [], "guardrails": g}
        if not self.ready:
            g["similarity"] = "retrieval index unavailable"
            return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": g}
        text, sources, sim = self.answer(question)
        g["similarity"] = round(float(sim), 4)
        clean, actions = sanitize(text)
        g["output_guard"] = actions
        return {"answer": clean, "refused": text == REFUSAL, "sources": sources, "guardrails": g}
