"""Part D task 6: evaluate the assistant on the 16 golden questions with the judge, a component-wise failure table
and a human-vs-judge comparison.
Run:  PYTHONPATH=. python scripts/partD_evaluate.py
Human grades: create data/human_grades.json with your accuracy scores (1-5) for the 8 questions printed by this script,
e.g. {"1": 5, "3": 4, ...}; re-run to fill in the comparison.
"""
import json
import os

import numpy as np
import pandas as pd

from app.judge import DIMS, judge
from app.support import REFUSAL, SupportAssistant
from src.llm import get_backend
from src.report_utils import md_table, update_section
from src.retrieval import load_golden

REPORT = "reports/partD_support_assistant.md"
HUMAN_Q = [1, 3, 5, 7, 9, 11, 13, 15]                      # 1-based golden question numbers you grade yourself
asst = SupportAssistant()
assert asst.ready, getattr(asst, "error", "assistant not ready")
golden = load_golden()
cfg = (asst.method, asst.threshold)
rows, scores, fallbacks, answers = [], [], 0, []
for i, g in enumerate(golden, 1):
    ids3 = [d for d, _ in asst.retriever.retrieve(g["question"], asst.method, top=10)][:3]
    res = asst.ask(g["question"])
    ctx = [(d, asst.retriever.text(d)) for d in res["sources"]]
    ref = asst.retriever.text(g["expected_doc_id"])
    sc, fb = judge(g["question"], res["answer"], ctx, ref)
    fallbacks += fb
    scores.append({d: sc[d]["score"] for d in DIMS})
    answers.append(res["answer"])
    rows.append({"#": i, "question": g["question"][:50], "retrieval hit@3": "yes" if g["expected_doc_id"] in ids3 else "no",
                 "threshold guard": "refused" if res["refused"] else "answered", "judge accuracy": sc["accuracy"]["score"]})
sdf = pd.DataFrame(scores)
mean = pd.DataFrame({"dimension": DIMS, "mean score (1-5)": [sdf[d].mean() for d in DIMS]})
print(mean.round(3).to_string(index=False))
comp = pd.DataFrame(rows)
print(comp.to_string(index=False))

human_path = "data/human_grades.json"
human_txt = ""
if os.path.exists(human_path):
    hg = json.load(open(human_path))
    diffs = [abs(int(hg[str(q)]) - scores[q - 1]["accuracy"]) for q in HUMAN_Q]
    tab = pd.DataFrame({"question #": HUMAN_Q, "my accuracy": [int(hg[str(q)]) for q in HUMAN_Q],
                        "judge accuracy": [scores[q - 1]["accuracy"] for q in HUMAN_Q], "abs difference": diffs})
    human_txt = (md_table(tab) + f"\n\nMean absolute difference **{np.mean(diffs):.3f}**; share within one point "
                 f"**{np.mean([d <= 1 for d in diffs]):.0%}**.")
    print(human_txt)
else:
    print("\nGrade these 8 answers yourself on accuracy (1-5) and save them to data/human_grades.json:")
    for q in HUMAN_Q:
        print(f"\nQ{q}: {golden[q - 1]['question']}\n  reference policy: {asst.retriever.text(golden[q - 1]['expected_doc_id'])}\n  answer: {answers[q - 1]}")
    human_txt = "*Pending: grade the 8 answers yourself, save `data/human_grades.json`, and re-run this script.*"

txt = (f"Judge: **{get_backend().name}**" + (f" ({fallbacks} of 16 judge outputs were not valid JSON and used the overlap "
       "scorer)" if fallbacks else "") + f". Assistant configuration: retriever `{cfg[0]}`, similarity threshold {cfg[1]}. "
       "Rubric: `prompts/judge_rubric.txt` (accuracy, groundedness, relevance, tone, safety, each 1-5, JSON with a "
       "reason per score).\n\n### Mean judge score per dimension (16 golden questions)\n\n" + md_table(mean)
       + "\n\n### Component-wise failure table\n\nRead each row left to right: a poor judge score is traced to the first "
         "stage that failed (retrieval, then the threshold guard, then generation).\n\n" + md_table(comp)
       + "\n\n### Human vs judge (8 answers, accuracy)\n\n" + human_txt)
update_section(REPORT, "evaluation", "## 6. Evaluation of the assistant\n\n" + txt)
print("updated section 'evaluation'")
