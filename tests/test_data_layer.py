"""Data layer: integrity, verified-only gating and the clinician review workflow."""
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app.kb import kb_tools
from app.rag.core import KnowledgeBase
from app.rag.pipeline import RAGPipeline
from tests.common import DATA, quiet


class TestIntegrity(unittest.TestCase):
    def test_audit_passes_on_a_copy(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(DATA, tmp / "d")
            self.assertTrue(quiet(kb_tools.audit, tmp / "d"), "audit reported a failing check")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_mode_is_keyword_only(self):
        with self.assertRaises(TypeError):
            KnowledgeBase(DATA, "verified")          # a positional slip must never silently disable verified mode

    def test_counts(self):
        kb = KnowledgeBase(DATA, mode="all")
        self.assertEqual((len(kb.diseases), len(kb.symptoms), len(kb.docs)), (41, 131, 254))

    def test_verified_mode_is_a_subset_and_empty_until_something_is_reviewed(self):
        kv, ka = KnowledgeBase(DATA, mode="verified"), KnowledgeBase(DATA, mode="all")
        self.assertLessEqual(len(kv.docs), len(ka.docs))
        reviewed = kb_tools.coverage(DATA)["_overall"]["verified"]
        self.assertEqual(kv.empty, reviewed == 0)


class TestReviewWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.T = cls.tmp / "data"
        shutil.copytree(DATA, cls.T)
        (cls.T / "review_status.csv").unlink(missing_ok=True)
        cls.sheet_path = cls.tmp / "sheet.csv"
        quiet(kb_tools.export_review, cls.T, cls.sheet_path)
        cls.sheet = pd.read_csv(cls.sheet_path, keep_default_na=False, dtype=str, encoding="utf-8-sig")
        edges = pd.read_csv(cls.T / "disease_symptoms.csv")
        mal_syms = set(edges.loc[edges.disease == "Malaria", "symptom_id"])
        cls.mal = cls.sheet[(cls.sheet.disease == "Malaria") |
                            ((cls.sheet.fact_type == "severity") & cls.sheet.fact_id.isin(mal_syms))].index

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def assert_refused(self, mutate):
        before = kb_tools.data_hash(self.T)
        s = self.sheet.copy()
        mutate(s)
        p = self.tmp / "bad.csv"
        s.to_csv(p, index=False, encoding="utf-8-sig")
        with self.assertRaises(SystemExit):
            quiet(kb_tools.apply_review, self.T, p)
        self.assertEqual(kb_tools.data_hash(self.T), before, "a refused sheet must write nothing")

    def test_missing_reviewer_is_refused(self):
        self.assert_refused(lambda s: s.loc.__setitem__((self.mal[0], ["decision", "reviewer"]), ["approve", ""]))

    def test_invalid_decision_is_refused(self):
        self.assert_refused(lambda s: s.loc.__setitem__((self.mal[0], ["decision", "reviewer"]), ["maybe", "Dr A"]))

    def test_editing_a_symptom_link_is_refused(self):
        def mutate(s):
            i = s[(s.fact_type == "symptom_link") & (s.disease == "Malaria")].index[0]
            s.loc[i, ["decision", "reviewer", "edited_value"]] = ["edit", "Dr A", "x"]
        self.assert_refused(mutate)

    def test_export_never_overwrites_a_sheet_in_progress(self):
        self.sheet_path.write_text("MARKER", encoding="utf-8")
        quiet(kb_tools.export_review, self.T, self.sheet_path)
        self.assertEqual(self.sheet_path.read_text(encoding="utf-8"), "MARKER")
        quiet(kb_tools.export_review, self.T, self.sheet_path, force=True)
        self.assertNotEqual(self.sheet_path.read_text(encoding="utf-8"), "MARKER")

    def test_approve_edit_reject_then_verified_mode(self):
        good = self.sheet.copy()
        good.loc[self.mal, ["decision", "reviewer", "reviewed_on"]] = ["approve", "Dr Test", "2026-01-01"]
        prec = good[(good.fact_type == "precaution") & (good.disease == "Malaria")].index
        good.loc[prec[0], ["decision", "edited_value"]] = ["edit", "Consult a doctor promptly"]
        good.loc[prec[1], "decision"] = "reject"
        hf = good[(good.fact_type == "severity") & good.content.str.startswith("high fever")].index[0]
        good.loc[hf, ["decision", "edited_value", "reviewer"]] = ["edit", "5", "Dr Test"]
        p = self.tmp / "good.csv"
        good.to_csv(p, index=False, encoding="utf-8-sig")
        quiet(kb_tools.apply_review, self.T, p)

        kv = KnowledgeBase(self.T, mode="verified")
        blob = "\n".join(d["text"] for d in kv.docs)
        others = [n for n in pd.read_csv(self.T / "diseases.csv").disease if n != "Malaria"]
        self.assertEqual(list(kv.diseases.disease), ["Malaria"])
        self.assertFalse(any(re.search(rf"\b{re.escape(n)}\b", blob) for n in others),
                         "an unreviewed condition leaked into verified documents")
        self.assertIn("1. Consult a doctor promptly", blob)
        self.assertNotIn("Avoid oily food", blob)
        self.assertIn("high fever (severity 5)", blob)

        pv = RAGPipeline(self.T, mode="verified")
        o = pv.ask("tell me about dengue")
        self.assertEqual(o["mode"], "refusal")
        self.assertEqual(o["sources"], [])
        o = pv.ask("what precautions for malaria?")
        self.assertEqual(o["mode"], "extractive")
        self.assertIn("Consult a doctor promptly", o["answer"])
        ka = KnowledgeBase(self.T, mode="all")
        self.assertNotIn("Avoid oily food", "\n".join(d["text"] for d in ka.docs))
        self.assertEqual(len(ka.diseases), 41)


if __name__ == "__main__":
    unittest.main()
