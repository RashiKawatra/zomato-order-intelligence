"""Ticket triage: prompt-engineered classification with deterministic (greedy) decoding."""
import json
import re

from src.llm import LABELS, get_backend


def classify_ticket(text, prompt):
    """Run the model with the given prompt template ({ticket} is replaced by the ticket text).
    Returns (label, raw_output, valid). Unparsable or invalid output -> label None, valid False (counted as an error)."""
    filled = prompt.replace("{ticket}", text)
    raw = get_backend().triage_json(filled, text)
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    try:
        label = json.loads(m.group(0))["category"] if m else None
    except (json.JSONDecodeError, KeyError, TypeError):
        label = None
    if label in LABELS:
        return label, raw, True
    return None, raw, False
