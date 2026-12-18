"""
chroma_adapter.py - use an existing ChromaDB / sentence-transformers retriever inside the guarded pipeline.

The adapter takes only *ids and similarity scores* from Chroma. The text of every document comes from the
current knowledge base, so:
  * a stale vector store (built before a fact was corrected or rejected) cannot serve outdated text,
  * ids that are not in the knowledge base are dropped (this is how verified-only mode stays airtight),
  * a similarity cutoff (min_score) stops irrelevant questions from retrieving anything at all.
"""
from __future__ import annotations


class ChromaTextRetriever:
    """inner: anything with .search(query, top_k=N) -> [{"id", "distance", ...}] (your app/rag/retriever.py).
    metric: how Chroma's distance maps to cosine similarity for NORMALISED embeddings:
      "l2"      (Chroma's default, squared L2)  ->  similarity = 1 - distance / 2
      "cosine"  (collection created with hnsw:space=cosine)  ->  similarity = 1 - distance
    min_score: similarity below which the best hit is not trusted. Calibrate it for your model (see README)."""

    def __init__(self, kb, inner, *, metric: str = "l2", min_score: float = 0.35):
        if metric not in ("l2", "cosine"):
            raise ValueError("metric must be 'l2' or 'cosine'")
        self.kb, self.inner, self.metric, self.min_score = kb, inner, metric, min_score

    def similarity(self, distance: float) -> float:
        return 1.0 - distance / 2.0 if self.metric == "l2" else 1.0 - distance

    def search(self, query: str, k: int = 5, doc_types: set[str] | None = None):
        out = []
        for item in self.inner.search(query, top_k=max(4 * k, 20)):
            doc = self.kb.doc_by_id.get(item["id"])
            if doc is None:                      # stale, rejected or not-yet-verified: never served
                continue
            if doc_types and doc["metadata"]["doc_type"] not in doc_types:
                continue
            out.append((doc, self.similarity(item["distance"])))
            if len(out) == k:
                break
        return out
