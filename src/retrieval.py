"""Part D retrieval: embeddings, ChromaDB (cosine), BM25, reciprocal rank fusion, optional cross-encoder.

Every document is indexed as the string "<doc_id>: <text>" for every retriever, because customers quote policy ids.
Embedding backend: EMBED_BACKEND=auto (default: all-MiniLM-L6-v2 if it can be loaded, else TF-IDF cosine) | minilm | tfidf.
"""
import json
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS_PATH = ROOT / "data" / "help_center.json"
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
CHROMA_PATH = str(ROOT / "chroma_store")
COLLECTION = "help_center"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60


def tokenize(text):
    """Letters and digits only, so ZPOL-GC-04 becomes zpol, gc, 04 (a whitespace split would not match queries)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_docs():
    raw = json.load(open(DOCS_PATH, encoding="utf-8"))
    return [{"doc_id": d["doc_id"], "text": d["text"], "indexed": f'{d["doc_id"]}: {d["text"]}',
             "category": d["doc_id"].split("-")[1]} for d in raw]          # category = two letters after "ZPOL-"


def load_golden():
    return json.load(open(GOLDEN_PATH, encoding="utf-8"))


def split_recursive(text, chunk_size=300, seps=("\n\n", "\n", ". ", " ")):
    """Small recursive character splitter: keeps text whole if it fits, else splits on the coarsest separator."""
    if len(text) <= chunk_size:
        return [text]
    for sep in seps:
        parts = text.split(sep)
        if len(parts) > 1:
            chunks, cur = [], ""
            for p in parts:
                cand = (cur + sep + p) if cur else p
                if len(cand) <= chunk_size:
                    cur = cand
                else:
                    if cur:
                        chunks.append(cur)
                    cur = p
            if cur:
                chunks.append(cur)
            return [c for ch in chunks for c in split_recursive(ch, chunk_size, seps[1:] or (" ",))]
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


class Embedder:
    def __init__(self, backend=None):
        self.backend = (backend or os.environ.get("EMBED_BACKEND", "auto")).lower()
        self.model = None
        self.vec = None
        if self.backend in ("auto", "minilm"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(MINILM)
                self.backend = "minilm"
            except Exception as e:
                if self.backend == "minilm":
                    raise
                print(f"[retrieval] all-MiniLM-L6-v2 unavailable ({type(e).__name__}); using TF-IDF cosine stand-in")
                self.backend = "tfidf"
        self.label = ("dense (all-MiniLM-L6-v2)" if self.backend == "minilm"
                      else "dense stand-in (TF-IDF cosine, MiniLM unavailable)")

    def fit(self, texts):
        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True).fit(texts)   # deterministic
        return self

    @property
    def dim(self):
        return 384 if self.backend == "minilm" else len(self.vec.vocabulary_)

    def encode(self, texts):
        if self.backend == "minilm":
            return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True), dtype=float)
        return self.vec.transform(list(texts)).toarray().astype(float)       # L2-normalised rows (zero row if no known word)


class BM25:
    """Okapi BM25: term frequency, inverse document frequency (Lucene form, always positive) and length normalisation."""

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs_tokens, k1, b
        self.N = len(docs_tokens)
        self.avgdl = sum(len(d) for d in docs_tokens) / self.N
        df = {}
        for d in docs_tokens:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()}

    def scores(self, q_tokens):
        out = np.zeros(self.N)
        for i, d in enumerate(self.docs):
            dl = len(d)
            for t in set(q_tokens):
                if t in self.idf:
                    f = d.count(t)
                    if f:
                        out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return out


def rrf(dense_ids, bm25_ids, k=RRF_K, top=10):
    """Reciprocal rank fusion of the two top-10 lists: 1/(k + rank_dense) + 1/(k + rank_bm25)."""
    score = {}
    for ranked in (dense_ids, bm25_ids):
        for r, d in enumerate(ranked, 1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + r)
    dense_rank = {d: r for r, d in enumerate(dense_ids, 1)}
    order = sorted(score, key=lambda d: (-score[d], dense_rank.get(d, 99)))
    return order[:top], score


class Retriever:
    def __init__(self, embedder=None, use_cross_encoder=True):
        self.docs = load_docs()
        self.ids = [d["doc_id"] for d in self.docs]
        self.indexed = [d["indexed"] for d in self.docs]
        self.emb = (embedder or Embedder()).fit(self.indexed)
        self.vecs = self.emb.encode(self.indexed)
        self.bm25 = BM25([tokenize(t) for t in self.indexed])
        self.ce, self.ce_label = None, "cross-encoder unavailable: row (d) is identical to row (c)"
        if use_cross_encoder:
            try:
                from sentence_transformers import CrossEncoder
                self.ce = CrossEncoder(CROSS_ENCODER)
                self.ce_label = f"cross-encoder {CROSS_ENCODER}"
            except Exception as e:
                print(f"[retrieval] cross-encoder unavailable ({type(e).__name__}); row (d) = row (c)")

    def dense(self, q, top=10):
        qv = self.emb.encode([q])[0]
        sims = self.vecs @ qv
        order = np.argsort(-sims, kind="stable")[:top]
        return [(self.ids[i], float(sims[i])) for i in order]

    def bm25_rank(self, q, top=10):
        s = self.bm25.scores(tokenize(q))
        order = [i for i in np.argsort(-s, kind="stable") if s[i] > 0][:top]     # positive scores only
        return [(self.ids[i], float(s[i])) for i in order]

    def hybrid(self, q, top=10):
        ids, score = rrf([d for d, _ in self.dense(q)], [d for d, _ in self.bm25_rank(q)], top=top)
        return [(d, score[d]) for d in ids]

    def rerank(self, q, top=10):
        cand = self.hybrid(q, top)
        if self.ce is None:
            return cand
        text = dict(zip(self.ids, self.indexed))
        sc = self.ce.predict([(q, text[d]) for d, _ in cand])
        order = np.argsort(-np.asarray(sc), kind="stable")
        return [(cand[i][0], float(sc[i])) for i in order]

    def retrieve(self, q, method="hybrid", top=3):
        fn = {"dense": self.dense, "bm25": self.bm25_rank, "hybrid": self.hybrid, "rerank": self.rerank}[method]
        return fn(q, 10)[:top]

    def text(self, doc_id):
        return next(d["text"] for d in self.docs if d["doc_id"] == doc_id)


# ------------------------------------------------------------------ ChromaDB (persisted, cosine distance)
def build_collection(retriever, path=CHROMA_PATH):
    import chromadb
    client = chromadb.PersistentClient(path=path)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    try:                                                              # Chroma 1.x
        col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    except Exception:                                                 # older Chroma
        col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=retriever.ids, embeddings=retriever.vecs.tolist(), documents=retriever.indexed,
            metadatas=[{"category": d["category"]} for d in retriever.docs])
    return col


def get_collection(path=CHROMA_PATH):
    import chromadb
    return chromadb.PersistentClient(path=path).get_collection(COLLECTION)


def chroma_query(col, retriever, q, n=3, category=None):
    """Return [(doc_id, similarity)] with similarity = 1 - cosine distance. A query with no known word has no vector."""
    qv = retriever.emb.encode([q])[0]
    if np.linalg.norm(qv) == 0:
        return []
    kw = {"where": {"category": category}} if category else {}
    res = col.query(query_embeddings=[qv.tolist()], n_results=n, **kw)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]
