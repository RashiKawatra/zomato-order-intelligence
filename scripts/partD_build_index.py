"""Part D task 2: build the retrieval index and the persisted ChromaDB collection (one command rebuilds it).
Run:  PYTHONPATH=. python scripts/partD_build_index.py
"""
import numpy as np
import pandas as pd

from src.report_utils import md_table, update_section
from src.retrieval import CHROMA_PATH, Retriever, build_collection, chroma_query, split_recursive

REPORT = "reports/partD_support_assistant.md"
r = Retriever(use_cross_encoder=False)
emb = r.emb
print("embedding backend:", emb.label)

assert r.vecs.shape == (18, emb.dim), r.vecs.shape
norms = np.linalg.norm(r.vecs, axis=1)
assert np.all(np.abs(norms - 1) < 1e-6), "a vector is not unit length"
print(f"index assertions passed: 18 vectors of dimension {emb.dim}, all unit length (max |norm-1| = {np.abs(norms - 1).max():.2e})")

max_text = max(len(d["text"]) for d in r.docs)
max_idx = max(len(d["indexed"]) for d in r.docs)
chunks_text = [split_recursive(d["text"], 300) for d in r.docs]
chunks_idx = [split_recursive(d["indexed"], 300) for d in r.docs]
assert all(len(c) == 1 for c in chunks_text) and all(len(c) == 1 for c in chunks_idx)
print(f"longest policy text {max_text} chars; longest indexed string {max_idx} chars; all 18 documents stay one chunk")

col = build_collection(r)
count = col.count()
res = chroma_query(col, r, "I need a refund for an order I cancelled", n=3, category="RF")
print("collection count:", count)
print("metadata-filtered query (category = RF):", [(i, round(s, 4)) for i, s in res])
assert all(i.startswith("ZPOL-RF") for i, _ in res)

txt = (f"Embedding model: **{emb.label}**; vector dimension {emb.dim}; normalised embeddings, the same model for "
       "documents and queries. Assertions passed: 18 vectors, correct dimension, every vector has unit length "
       f"(largest deviation {np.abs(norms - 1).max():.1e}).\n\n"
       "Every document is indexed as the string `<doc_id>: <text>` (for example `ZPOL-GC-04: Gift cards are valid ...`) "
       "for all retrievers and for the similarity guard, because customers quote policy identifiers.\n\n"
       + md_table(pd.DataFrame([["policy text alone", max_text, "1 chunk each (18 documents)"],
                                ["indexed string `<doc_id>: <text>`", max_idx, "1 chunk each (18 documents)"]],
                               columns=["what is measured", "longest length (characters)", "recursive splitter, chunk size 300"]))
       + "\n\nOne document is one chunk. Each policy is a short, self-contained rule; cutting it would separate a "
         "condition from its amount or deadline and make retrieval worse, not better.\n\n"
         f"ChromaDB persisted in `chroma_store/` (listed in `.gitignore`; rebuilt by `scripts/partD_build_index.py`), "
         f"collection `help_center`, cosine distance (similarity = 1 - distance), metadata `category` = the two "
         f"letters after `ZPOL-`. **Collection count: {count}.**\n\n"
         "Metadata-filtered query, `where category = 'RF'` (refund policies only), query *I need a refund for an "
         "order I cancelled*:\n\n" + md_table(pd.DataFrame([(i, f"{s:.4f}") for i, s in res],
                                                           columns=["doc_id", "similarity"])))
update_section(REPORT, "index", "## 2. Retrieval index\n\n" + txt)
print("updated section 'index'")
