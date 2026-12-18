"""ChromaDB adapter: text always comes from the knowledge base, stale ids are dropped, cutoff is honoured."""
import unittest

from app.rag.chroma_adapter import ChromaTextRetriever
from app.rag.core import KnowledgeBase
from app.rag.pipeline import RAGPipeline
from tests.common import DATA


class StubChroma:
    """Stands in for app/rag/retriever.py. Returns fixed hits; the stored text is deliberately wrong/stale."""

    def __init__(self, hits):
        self.hits, self.calls = hits, []

    def search(self, query, top_k=5):
        self.calls.append((query, top_k))
        return [{"id": i, "text": "STALE TEXT STORED IN CHROMA", "metadata": {}, "distance": d}
                for i, d in self.hits][:top_k]


class TestAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase(DATA, mode="all")

    def test_text_comes_from_the_knowledge_base_not_from_chroma(self):
        ad = ChromaTextRetriever(self.kb, StubChroma([("disease_overview::D001", 0.4)]))
        doc, _ = ad.search("anything", k=1)[0]
        self.assertEqual(doc["text"], self.kb.doc_by_id["disease_overview::D001"]["text"])
        self.assertNotIn("STALE", doc["text"])

    def test_ids_missing_from_the_knowledge_base_are_dropped(self):
        ad = ChromaTextRetriever(self.kb, StubChroma([("disease_overview::D999", 0.1), ("symptom::S999", 0.2),
                                                      ("disease_overview::D001", 0.5)]))
        self.assertEqual([d["id"] for d, _ in ad.search("x", k=5)], ["disease_overview::D001"])

    def test_doc_type_filter(self):
        ad = ChromaTextRetriever(self.kb, StubChroma([("disease_overview::D001", 0.1), ("symptom::S002", 0.2)]))
        self.assertEqual([d["id"] for d, _ in ad.search("x", k=5, doc_types={"symptom"})], ["symptom::S002"])

    def test_distance_to_similarity(self):
        l2 = ChromaTextRetriever(self.kb, StubChroma([]), metric="l2")
        cos = ChromaTextRetriever(self.kb, StubChroma([]), metric="cosine")
        self.assertAlmostEqual(l2.similarity(0.4), 0.8)
        self.assertAlmostEqual(cos.similarity(0.4), 0.6)
        with self.assertRaises(ValueError):
            ChromaTextRetriever(self.kb, StubChroma([]), metric="euclid")

    def pipe(self, hits, **kw):
        inner = StubChroma(hits)
        return RAGPipeline(DATA, text_retriever=lambda kb: ChromaTextRetriever(kb, inner, **kw)), inner

    def test_irrelevant_question_is_refused_when_similarity_is_below_the_cutoff(self):
        pipe, inner = self.pipe([("disease_overview::D001", 1.8)])          # similarity 0.1 < 0.35
        o = pipe.ask("what is the capital of France?")
        self.assertEqual((o["mode"], o["sources"]), ("refusal", []))
        self.assertTrue(inner.calls, "the injected retriever must actually be used")

    def test_relevant_hit_above_the_cutoff_is_served_from_the_knowledge_base(self):
        pipe, _ = self.pipe([("disease_overview::D001", 0.5)])              # similarity 0.75
        o = pipe.ask("general wellness advice please")
        self.assertEqual(o["sources"], ["disease_overview::D001"])
        self.assertNotIn("STALE", o["answer"])

    def test_cutoff_is_configurable(self):
        pipe, _ = self.pipe([("disease_overview::D001", 1.0)], min_score=0.6)   # similarity 0.5 < 0.6
        self.assertEqual(pipe.ask("general wellness advice please")["mode"], "refusal")

    def test_verified_mode_cannot_be_bypassed_by_a_stale_vector_store(self):
        inner = StubChroma([("disease_overview::D001", 0.1), ("disease_precautions::D001", 0.1)])
        pipe = RAGPipeline(DATA, mode="verified", text_retriever=lambda kb: ChromaTextRetriever(kb, inner))
        if not pipe.kb.empty:
            self.skipTest("some facts have been reviewed, so verified mode is no longer empty")
        o = pipe.ask("general wellness advice please")
        self.assertEqual((o["mode"], o["sources"]), ("refusal", []))


if __name__ == "__main__":
    unittest.main()
