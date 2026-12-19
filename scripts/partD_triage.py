"""Part D task 1: prompt-engineered ticket triage (zero-shot vs few-shot) on the same 100 tickets.
Run:  PYTHONPATH=. python scripts/partD_triage.py        (LLM_BACKEND=stub forces the deterministic stub)
Writes prompts/triage_zero_shot.txt, prompts/triage_few_shot.txt and the 'triage' section of reports/partD_support_assistant.md.
"""
import numpy as np
import pandas as pd

from app.triage import classify_ticket
from src.llm import LABELS, get_backend
from src.report_utils import md_table, update_section

REPORT = "reports/partD_support_assistant.md"
np.random.seed(42)
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)                       # the 100 evaluation tickets
eval_texts = set(sample["text"])

HEADER = ("Role: You are a customer-support ticket triage assistant for a food-delivery platform.\n"
          "Task: Classify the customer ticket into exactly one category.\n"
          f"Allowed labels: {', '.join(LABELS)}\n"
          "Constraints: Choose exactly one label from the allowed list. Do not explain. Output nothing else.\n"
          'Output format: JSON with one key, for example {"category": "refund"}\n')
# few-shot examples: one per category, texts that do NOT occur in the evaluation sample (compared by text, not ticket_id)
pool = tickets[~tickets["text"].isin(eval_texts)]
examples = []
for cat in LABELS:
    unused = sorted(pool.loc[pool["category"] == cat, "text"].unique())
    assert len(unused) >= 11, f"only {len(unused)} unused distinct texts for {cat}"
    examples.append((unused[0], cat))
assert not any(t in eval_texts for t, _ in examples), "few-shot example text occurs in the evaluation sample"
print("few-shot example texts are disjoint from the 100 evaluation tickets (asserted); "
      f"min unused distinct texts per category = {min(pool.groupby('category')['text'].nunique())}")
shots = "\n".join(f'Ticket: {t}\nAnswer: {{"category": "{c}"}}\n' for t, c in examples)
zero = HEADER + "\nTicket: {ticket}\nAnswer:"
few = HEADER + "\nWorked examples:\n" + shots + "\nNow classify this ticket.\nTicket: {ticket}\nAnswer:"
open("prompts/triage_zero_shot.txt", "w", encoding="utf-8").write(zero + "\n")
open("prompts/triage_few_shot.txt", "w", encoding="utf-8").write(few + "\n")

backend = get_backend()
print("LLM backend:", backend.name)


def evaluate(template):
    rows = []
    for _, r in sample.iterrows():
        label, raw, ok = classify_ticket(r["text"], template)
        rows.append({"true": r["category"], "pred": label, "valid": ok})
    return pd.DataFrame(rows)


def report_for(name, df):
    acc = float((df["pred"] == df["true"]).mean())
    invalid = float((~df["valid"]).mean())
    per = []
    for c in LABELS:
        tp = int(((df.pred == c) & (df.true == c)).sum())
        npred, nact = int((df.pred == c).sum()), int((df.true == c).sum())
        per.append({"class": c, "support": nact, "precision": tp / npred if npred else 0.0,
                    "recall": tp / nact if nact else 0.0})
    cm = pd.crosstab(df.true, df.pred).reindex(index=LABELS, columns=LABELS, fill_value=0)
    cm.insert(0, "actual \\ predicted", cm.index)
    return acc, invalid, pd.DataFrame(per), cm


res = {}
out = ["Both prompts are evaluated on exactly the same 100 tickets (`tickets.sample(100, random_state=42)`). "
       "Decoding is greedy (`do_sample=False`). Output that cannot be parsed into one of the six labels counts as an "
       f"invalid output and as an error. LLM backend used: **{backend.name}**.\n"]
for name, tpl in [("zero-shot", zero), ("few-shot", few)]:
    df = evaluate(tpl)
    res[name] = df
    acc, inv, per, cm = report_for(name, df)
    print(f"{name}: accuracy {acc:.3f}, invalid-output rate {inv:.3f}")
    out.append(f"### {name} prompt\n\nAccuracy **{acc:.3f}**, invalid-output rate **{inv:.3f}** "
               f"({int((~df.valid).sum())} of 100).\n")
    out.append(md_table(per) + "\n")
    out.append("6 x 6 confusion matrix (rows actual, columns predicted; invalid outputs are not in the matrix):\n")
    out.append(md_table(cm) + "\n")
z, f = res["zero-shot"], res["few-shot"]
changed = int((z["pred"].fillna("invalid") != f["pred"].fillna("invalid")).sum())
dz, df_ = float((z.pred == z.true).mean()), float((f.pred == f.true).mean())
if backend.name.startswith("stub"):
    para = (f"With the deterministic stub the prompt text is not used (keyword rules only), so both prompts behave "
            f"identically by construction ({changed} predictions differ). Run the script with the Qwen model "
            "available to see what the few-shot examples really change.")
else:
    para = (f"The few-shot examples changed {changed} of the 100 predictions; accuracy moved from {dz:.3f} to {df_:.3f}. "
            "Rewrite this paragraph in your own words after looking at the confusion matrices: which classes were "
            "confused with each other, and did the examples reduce invalid or off-format outputs?")
out.append("### What the few-shot examples changed\n\n" + para + "\n")
out.append("Few-shot example tickets (none of these texts occurs in the evaluation sample):\n\n" +
           md_table(pd.DataFrame(examples, columns=["ticket text", "label"])) + "\n")
update_section(REPORT, "triage", "## 1. Prompt-engineered ticket triage\n\n" + "\n".join(out))
print("updated section 'triage' of", REPORT)
