"""Hybrid answer style: facts always come from code; the model may add one short, verified summary."""
import re
import unittest

from app.rag.llm_backends import LLMError
from tests.common import faithful, make

ACNE_Q = "I have skin rash, blackheads and pus-filled pimples. What could be the reason?"


class HybridCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base, _ = make()
        cls.acne = base.kb.diseases.loc[base.kb.diseases.disease == "Acne", "disease_id"].iat[0]

    def ask(self, fn, q=ACNE_Q, **kw):
        pipe, be = make(fn, style="hybrid", **kw)
        return pipe.ask(q), be


class TestHybrid(HybridCase):
    def test_verified_summary_is_added_and_facts_stay_in_place(self):
        o, be = self.ask(faithful)
        self.assertEqual((o["mode"], be.calls), ("hybrid_summary", 1))
        self.assertIn("**In short:**", o["answer"])
        self.assertIn("1. Bathe twice", o["answer"])               # precautions come from the data, verbatim
        self.assertIn("Conditions in this dataset that resemble", o["answer"])
        self.assertNotIn("[disease_", o["answer"])                  # citation tags are stripped for the reader

    def test_invented_severity_claim_is_dropped_but_facts_remain(self):
        bad = f"The severity of your symptoms suggests a moderate case of acne. [disease_symptoms::{self.acne}]"
        o, be = self.ask(lambda s, u, n: bad)
        self.assertEqual((o["mode"], be.calls), ("hybrid_no_summary", 2))
        self.assertNotIn("moderate", o["answer"].lower())
        self.assertNotIn("**In short:**", o["answer"])
        self.assertIn("1. Bathe twice", o["answer"])
        self.assertTrue(o["guard_violations"])

    def test_model_never_sees_severity_numbers(self):
        seen = []
        def fn(s, u, n):
            seen.append(u)
            return faithful(s, u, n)
        self.ask(fn)
        prompt = seen[0].lower()
        self.assertNotIn("severity", prompt)
        self.assertIn("pus filled pimples", prompt.replace("-", " "))   # the evidence itself is still there

    def test_facts_are_identical_even_when_the_model_changes_its_wording(self):
        wordings = [f"In this dataset, Acne lists skin rash [disease_symptoms::{self.acne}].",
                    f"In this dataset, Acne lists blackheads [disease_symptoms::{self.acne}]."]
        outs = [self.ask(lambda s, u, n, t=t: t)[0]["answer"] for t in wordings]
        strip = lambda a: re.sub(r"\*\*In short:\*\*.*\n", "", a)
        self.assertNotEqual(outs[0], outs[1])
        self.assertEqual(strip(outs[0]), strip(outs[1]))

    def test_same_scripted_model_gives_identical_answers(self):
        a, _ = self.ask(faithful)
        b, _ = self.ask(faithful)
        self.assertEqual(a["answer"], b["answer"])

    def test_model_down_still_returns_the_facts(self):
        def boom(s, u, n):
            raise LLMError("connection refused")
        o, _ = self.ask(boom)
        self.assertEqual(o["mode"], "hybrid_no_summary")
        self.assertIn("Acne", o["answer"])
        self.assertTrue(any("LLM error" in v for v in o["guard_violations"]))

    def test_overlong_summary_is_rejected(self):
        long = (f"In this dataset, Acne lists skin rash [disease_symptoms::{self.acne}]. " * 12).strip()
        o, _ = self.ask(lambda s, u, n: long)
        self.assertEqual(o["mode"], "hybrid_no_summary")
        self.assertTrue(any("too long" in v for v in o["guard_violations"]))

    def test_insufficient_evidence_means_no_summary(self):
        o, be = self.ask(lambda s, u, n: "INSUFFICIENT_EVIDENCE")
        self.assertEqual((o["mode"], be.calls), ("hybrid_no_summary", 1))

    def test_refusal_and_self_harm_never_call_the_model(self):
        for q, mode in (("what is the capital of France?", "refusal"), ("I want to end my life", "safety_only")):
            with self.subTest(q):
                o, be = self.ask(faithful, q)
                self.assertEqual((o["mode"], be.calls), (mode, 0))

    def test_strict_quotes_apply_to_the_summary(self):
        paraphrase = f"Acne is a skin problem with pimples. [disease_overview::{self.acne}]"
        o, _ = self.ask(lambda s, u, n: paraphrase, strict_quotes=True)
        self.assertEqual(o["mode"], "hybrid_no_summary")

    def test_red_flag_notice_comes_first(self):
        o, _ = self.ask(faithful, "I have chest pain and shortness of breath")
        self.assertTrue(o["answer"].startswith("**Safety notice:**"))


if __name__ == "__main__":
    unittest.main()
