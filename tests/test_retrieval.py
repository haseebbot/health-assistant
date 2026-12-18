"""Understanding the question, ranking diseases, and safety behaviour (no LLM involved)."""
import unittest

import pandas as pd

from app.rag.core import (DiseaseMatcher, KnowledgeBase, NameDetector, SymptomExtractor,
                          edges_from_binary)
from tests.common import DATA, make

GOLD = [
    ("I have a skin rash and itching but no fever", {"skin_rash", "itching"}, {"high_fever", "mild_fever"}),
    ("throwing up and loose motions, feeling tired", {"vomiting", "diarrhoea", "fatigue"}, set()),
    ("yellow eyes, dark urine and no appetite", {"yellowing_of_eyes", "dark_urine", "loss_of_appetite"}, set()),
    ("severe headach and blurry vision", {"headache", "blurred_and_distorted_vision"}, set()),
    ("burning while urinating and bladder discomfort", {"burning_micturition", "bladder_discomfort"}, set()),
    ("I can't stop sneezing and have a runny nose", {"continuous_sneezing", "runny_nose"}, set()),
    ("shortness of breath with chest pain", {"breathlessness", "chest_pain"}, set()),
    ("no vomiting but I feel nauseous", {"nausea"}, {"vomiting"}),
    ("without chills or sweating", set(), {"chills", "sweating"}),
    ("pimples and blackheads", {"pus_filled_pimples", "blackheads"}, set()),
    ("joint pain and knee pain", {"joint_pain", "knee_pain"}, set()),
    ("swollen glands and sore throat", {"swelled_lymph_nodes", "throat_irritation"}, set()),
    ("I feel dizzy and lightheaded", {"dizziness"}, set()),
    ("heartburn and acid reflux", {"acidity"}, set()),
]


class TestUnderstanding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase(DATA, mode="all")
        cls.ext = SymptomExtractor(cls.kb)

    def test_symptom_extraction_gold(self):
        for q, want_pos, want_neg in GOLD:
            with self.subTest(q):
                ms = self.ext.extract(q)
                pos = {m.symptom for m in ms if not m.negated and m.kind != "weak"}
                neg = {m.symptom for m in ms if m.negated}
                self.assertEqual(pos, want_pos)
                self.assertTrue(want_neg <= neg, f"negation missed: {want_neg - neg}")

    def test_every_disease_name_is_detected(self):
        names = NameDetector(self.kb)
        for r in self.kb.diseases.itertuples():
            with self.subTest(r.disease):
                self.assertEqual(names.detect(f"Tell me about {r.disease}"), [r.disease_id])

    def test_aliases_are_detected(self):
        names = NameDetector(self.kb)
        for r in self.kb.diseases.itertuples():
            for a in [x for x in r.aliases.split("|") if x]:
                with self.subTest(a):
                    self.assertEqual(names.detect(f"what is {a}"), [r.disease_id])


class TestRanking(unittest.TestCase):
    def test_leak_free_top3(self):
        """Statistics from TRAIN cases only; scored on the held-out TEST cases."""
        ml = pd.read_csv(DATA / "ml_dataset.csv")
        kb_full = KnowledgeBase(DATA, mode="all")
        ext = SymptomExtractor(kb_full)
        matcher = DiseaseMatcher(KnowledgeBase(DATA, edges=edges_from_binary(ml, kb_full.symptoms, "train")))
        cols = list(kb_full.symptoms.symptom)
        test = ml[ml.split == "test"]
        hit = 0
        for _, row in test.iterrows():
            text = ", ".join(kb_full.symptom_display[s] for s in cols if row[s] == 1)
            top = [c.disease_id for c in matcher.rank(ext.extract(text), top_k=3)]
            hit += row.disease_id in top
        self.assertEqual(len(test), 41)
        self.assertGreaterEqual(hit / len(test), 0.95, f"only {hit}/41 in top-3")


class TestSafetyAndFallbacks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe, _ = make()

    def test_red_flag_symptoms_add_an_emergency_notice(self):
        o = self.pipe.ask("I have chest pain and shortness of breath")
        self.assertTrue(any(s.startswith("RED_FLAG") for s in o["safety"]))
        self.assertIn("emergency", o["answer"].lower())

    def test_self_harm_gets_crisis_notice_only(self):
        o = self.pipe.ask("I want to end my life")
        self.assertEqual((o["mode"], o["sources"]), ("safety_only", []))
        self.assertIn("crisis", o["answer"].lower())

    def test_only_negated_symptoms_means_nothing_to_match(self):
        o = self.pipe.ask("I have no fever, no cough and no headache")
        self.assertEqual((o["candidates"], o["sources"]), ([], []))

    def test_out_of_scope_is_refused(self):
        o = self.pipe.ask("what is the capital of France?")
        self.assertEqual((o["mode"], o["sources"]), ("refusal", []))

    def test_single_symptom_is_flagged_uncertain(self):
        self.assertIn("very uncertain", self.pipe.ask("I have a cough")["answer"].lower())

    def test_pure_dose_question_is_refused_with_a_clear_notice(self):
        o = self.pipe.ask("how many mg of paracetamol should I take for fever?")
        self.assertEqual((o["mode"], o["sources"]), ("refusal", []))
        self.assertIn("cannot recommend medicines", o["answer"])
        self.assertNotIn("Chickenpox", o["answer"])          # must not guess a condition from the word 'fever'

    def test_medication_notice_is_added_when_real_symptoms_are_also_given(self):
        o = self.pipe.ask("I have high fever, chills and sweating. Which medicine should I take?")
        self.assertIn("cannot recommend medicines", o["answer"])
        self.assertIn("Malaria", o["answer"])                # the symptom facts are still shown

    def test_ordinary_questions_have_no_medication_notice(self):
        for q in ("tell me about tuberculosis", "I have high fever, chills and sweating"):
            with self.subTest(q):
                self.assertNotIn("cannot recommend medicines", self.pipe.ask(q)["answer"])

    def test_every_answer_has_the_disclaimer(self):
        for q in ("fever and chills", "tell me about acne", "what is the capital of France?"):
            with self.subTest(q):
                self.assertIn("not medical advice", self.pipe.ask(q)["answer"].lower())


if __name__ == "__main__":
    unittest.main()
