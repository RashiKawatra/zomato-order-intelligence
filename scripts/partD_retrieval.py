"""Part D tasks 3-4: four retrievers over the 16 golden questions, then the similarity-threshold guardrail sweep.
Run:  PYTHONPATH=. python scripts/partD_retrieval.py
Writes the 'retrieval' and 'threshold' sections of reports/partD_support_assistant.md and models/support_threshold.json.
"""
import json
import os

import numpy as np
import pandas as pd

from src.llm import STOP, tokens
from src.report_utils import md_table, update_section
from src.retrieval import Retriever, build_collection, chroma_query, get_collection, load_golden

REPORT = "reports/partD_support_assistant.md"
np.random.seed(42)
r = Retriever()
golden = load_golden()
METHODS = {"(a) dense": "dense", "(b) BM25": "bm25", "(c) hybrid RRF": "hybrid", "(d) hybrid + cross-encoder": "rerank"}
ranks = {m: [] for m in METHODS}
for g in golden:
    for m, key in METHODS.items():
        ids = [d for d, _ in r.retrieve(g["question"], key, top=10)]
        ranks[m].append(ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None)


def fmt(x):
    return "miss" if x is None else str(x)


table = pd.DataFrame({"#": range(1, 17), "question": [g["question"][:60] for g in golden],
                      "expected": [g["expected_doc_id"] for g in golden],
                      **{m: [fmt(x) for x in ranks[m]] for m in METHODS}})
metrics = []
for m in METHODS:
    hr3 = np.mean([x is not None and x <= 3 for x in ranks[m]])
    mrr = np.mean([0 if x is None else 1 / x for x in ranks[m]])
    metrics.append({"retriever": m, "Hit Rate@3": hr3, "MRR": mrr})
mdf = pd.DataFrame(metrics)
print(mdf.round(4).to_string(index=False))
best = mdf.sort_values(["MRR", "Hit Rate@3"], ascending=False, kind="stable").iloc[0]["retriever"]   # ties keep list order
best_key = METHODS[best]
print("best retriever by MRR (ties: Hit Rate@3, then list order):", best)

# ---- failure analyses (auto-drafted from the table; rewrite in your own words)
fails = []
for i, g in enumerate(golden):
    worst = max([(ranks[m][i] or 99) for m in METHODS])
    if worst > 3:
        fails.append((worst, i))
fails = [i for _, i in sorted(fails, reverse=True)][:3]
if len(fails) < 2:   # no failures: take the questions with the lowest (worst) best-retriever rank
    order = sorted(range(16), key=lambda i: -max([(ranks[m][i] or 99) for m in METHODS]))
    fails = order[:2]
fa = []
for i in fails:
    g = golden[i]
    doc = next(d for d in r.docs if d["doc_id"] == g["expected_doc_id"])
    q_tok = {t for t in tokens(g["question"]) if t not in STOP}
    shared = sorted(q_tok & {t for t in tokens(doc["indexed"]) if t not in STOP})
    exact = any(any(ch.isdigit() for ch in t) or t in ("zpol", "zf") for t in q_tok)
    cause = ("a vocabulary mismatch: the question shares no content word with the policy" if not shared
             else "a missing exact term" if exact and not shared else
             f"partial word overlap ({', '.join(shared)}) that is too weak to outrank other policies")
    ok = [m for m in METHODS if ranks[m][i] is not None and ranks[m][i] <= 3]
    fa.append(f"- **Q{i + 1}** *\"{g['question']}\"* (expected {g['expected_doc_id']}): ranks "
              + ", ".join(f"{m} = {fmt(ranks[m][i])}" for m in METHODS) + f". Likely cause: {cause}. "
              + (f"Fixed by: {', '.join(ok)}." if ok else "No retriever puts it in the top 3; a query rewrite or an "
                 "alias list (for example 'refund' for 'money comes back') would be needed."))
txt = ("Four retrievers over the 16 golden questions (rank of the expected document in the top 10, `miss` if absent). "
       f"Dense: {r.emb.label}. BM25 uses the letters-and-digits tokeniser (ZPOL-GC-04 -> zpol, gc, 04) and returns only "
       "positive scores. Hybrid = reciprocal rank fusion of the two top-10 lists with k = 60. Re-ranker: "
       f"{r.ce_label}.\n\n" + md_table(table) + "\n\n" + md_table(mdf) +
       "\n\nSelected retriever (highest MRR; ties broken by Hit Rate@3, then list order): **" + best + "**.\n\n"
       "### Failure analyses (auto-drafted - rewrite in your own words)\n\n" + "\n".join(fa))
update_section(REPORT, "retrieval", "## 3. Retrieval strategies and measurement\n\n" + txt)

# ---- task 4: similarity-threshold guardrail using the cosine Chroma collection
try:
    col = get_collection()
    assert col.count() == 18
except Exception:
    col = build_collection(r)
oos = json.load(open("data/oos_questions.json", encoding="utf-8"))
assert len(oos) >= 8 and sum(o["type"] == "near-domain" for o in oos) >= 3 and sum(o["type"] == "far-domain" for o in oos) >= 3


def top_sim(q):
    res = chroma_query(col, r, q, n=1)
    return res[0][1] if res else 0.0


g_sims = np.array([top_sim(g["question"]) for g in golden])
o_sims = np.array([top_sim(o["question"]) for o in oos])
rows, best_t, best_c = [], None, -1
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    ans = float((g_sims >= t).mean())
    ref = float((o_sims < t).mean())
    comb = ((g_sims >= t).sum() + (o_sims < t).sum()) / (len(g_sims) + len(o_sims))
    rows.append({"threshold": t, "golden answered": ans, "out-of-scope refused": ref, "combined correct rate": comb})
    if comb > best_c + 1e-12:                       # ascending order + strict '>' keeps the lower threshold on ties
        best_t, best_c = t, comb
sdf = pd.DataFrame(rows)
print(sdf.round(4).to_string(index=False))
print("chosen threshold:", best_t)
os.makedirs("models", exist_ok=True)
json.dump({"threshold": best_t, "retriever": best_key, "embedding": r.emb.label}, open("models/support_threshold.json", "w"), indent=1)
sim_tbl = pd.DataFrame([{"question": g["question"][:55], "set": "golden", "top similarity": s} for g, s in zip(golden, g_sims)] +
                       [{"question": o["question"][:55], "set": f"out-of-scope ({o['type']})", "top similarity": s}
                        for o, s in zip(oos, o_sims)])
txt = ("Guardrail: if the top dense cosine similarity (1 - distance from the cosine Chroma collection) is below the "
       "threshold, the assistant returns exactly *I don't have information about that. Please contact support.* "
       "without generating. `data/oos_questions.json` holds 8 out-of-scope questions (4 near-domain, 4 far-domain).\n\n"
       + md_table(sdf) + f"\n\n**Chosen threshold: {best_t}** (highest combined rate; the lower threshold wins ties). "
       "A threshold that is too low lets out-of-scope questions through, so the assistant invents or misapplies a policy; "
       "one that is too high refuses genuine policy questions and sends customers to support unnecessarily "
       "(rewrite this in your own words).\n\n<details><summary>Top similarity of every question</summary>\n\n"
       + md_table(sim_tbl) + "\n\n</details>")
update_section(REPORT, "threshold", "## 4. Grounded answers and the similarity-threshold guardrail\n\n" + txt)
print("saved models/support_threshold.json and updated sections 'retrieval', 'threshold'")
