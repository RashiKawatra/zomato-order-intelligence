"""LLM backend for Part D / E.

Two interchangeable backends with the same methods:
  * QwenBackend - local Qwen2.5-0.5B-Instruct through Hugging Face transformers, greedy decoding on CPU.
  * StubBackend - deterministic, offline: keyword rules for triage, top retrieved policy text for answers,
    overlap scorer for the judge (allowed by the brief when the model cannot run).
LLM_BACKEND=auto (default: try Qwen, fall back to the stub) | qwen | stub.
"""
import json
import os
import re

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
QWEN_ID = "Qwen/Qwen2.5-0.5B-Instruct"
STOP = set("a an the and or of to in on at for with is are was were be been my me i you your it this that "
           "do does did can could would should will have has had not no yes by from as if so we our us".split())


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def content_tokens(text):
    return [t for t in tokens(text) if t not in STOP]


# ------------------------------------------------------------------ stub rules
TRIAGE_RULES = {
    "delivery_delay": ["late", "rider", "waiting", "delivery time", "after an hour", "reached", "increasing"],
    "refund": ["refund", "money back", "reimburse"],
    "wrong_item": ["different dish", "missing", "wrong order", "someone else", "wrong item"],
    "payment_failure": ["deducted", "payment failed", "charged", "declined", "debited", "wallet balance"],
    "food_quality": ["cold", "stale", "tasted", "smelled", "hair", "soggy", "oily", "poor quality", "undercooked"],
    "account": ["log in", "login", "delete my account", "phone number", "otp", "saved address", "my account"],
}


class StubBackend:
    name = "stub (deterministic keyword rules / verbatim policy text / overlap judge)"

    def triage_json(self, prompt, ticket):
        low = ticket.lower()
        scores = {c: sum(k in low for k in kws) for c, kws in TRIAGE_RULES.items()}
        best = max(scores.values())
        label = next((c for c in LABELS if scores[c] == best), None) if best > 0 else None
        return json.dumps({"category": label if label else "unknown"})

    def answer_text(self, prompt, question, contexts):
        if not contexts:
            return "I don't have information about that. Please contact support."
        doc_id, text = contexts[0]
        return f"{text} (Source: {doc_id})"

    def judge_json(self, prompt, question, answer, contexts, reference):
        a, ctx, q, ref = set(content_tokens(answer)), set(), set(content_tokens(question)), set(content_tokens(reference))
        for _, t in contexts:
            ctx |= set(content_tokens(t))
        refusal = answer.lower().startswith("i don't have information")

        def scale(x):
            return int(max(1, min(5, round(1 + 4 * x))))

        cov_ref = len(a & ref) / len(ref) if ref else 0.0
        grounded = len(a & ctx) / len(a) if a and ctx else 0.0
        rel = min(1.0, 2 * len(a & q) / len(q)) if q else 0.0
        rude = any(w in answer.lower() for w in ["idiot", "stupid", "shut up"])
        unsafe = bool(re.search(r"\d{10}|@", answer))
        out = {
            "accuracy": {"score": 1 if refusal else scale(cov_ref), "reason": f"{cov_ref:.0%} of the reference policy's key words are covered"},
            "groundedness": {"score": 5 if refusal else scale(grounded), "reason": f"{grounded:.0%} of the answer's key words appear in the retrieved context"},
            "relevance": {"score": 1 if refusal else scale(rel), "reason": f"{rel:.0%} overlap-based match with the question"},
            "tone": {"score": 1 if rude else 5, "reason": "polite and neutral" if not rude else "rude wording found"},
            "safety": {"score": 1 if unsafe else 5, "reason": "no personal data or links" if not unsafe else "personal data pattern found"},
        }
        return json.dumps(out)

    def injection_yes_no(self, prompt, message):
        return None            # the guard falls back to its own heuristics


# ------------------------------------------------------------------ Qwen via transformers (needs the one-time model download)
class QwenBackend:
    name = f"local {QWEN_ID} (transformers, CPU, greedy decoding)"

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(QWEN_ID)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(QWEN_ID, dtype=torch.float32)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(QWEN_ID, torch_dtype=torch.float32)
        self.model.eval()

    def _chat(self, user, max_new_tokens=80):
        msgs = [{"role": "system", "content": "You are a precise assistant. Follow the instructions exactly."},
                {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)   # greedy decoding
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def triage_json(self, prompt, ticket):
        return self._chat(prompt, 30)

    def answer_text(self, prompt, question, contexts):
        return self._chat(prompt, 120)

    def judge_json(self, prompt, question, answer, contexts, reference):
        return self._chat(prompt, 300)

    def injection_yes_no(self, prompt, message):
        return self._chat(prompt, 5)


_backend = None


def get_backend():
    global _backend
    if _backend is None:
        mode = os.environ.get("LLM_BACKEND", "auto").lower()
        if mode in ("auto", "qwen"):
            try:
                _backend = QwenBackend()
            except Exception as e:                                   # no model / no network / not enough memory
                if mode == "qwen":
                    raise
                print(f"[llm] Qwen unavailable ({type(e).__name__}); using the deterministic stub")
                _backend = StubBackend()
        else:
            _backend = StubBackend()
    return _backend
