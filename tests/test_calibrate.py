import unittest

from app.rag import calibrate


class FakeInner:
    def __init__(self, distance_by_query, default):
        self.d, self.default = distance_by_query, default

    def search(self, query, top_k=1):
        return [{"id": "x", "distance": self.d.get(query, self.default)}]


class TestCalibrate(unittest.TestCase):
    def test_clean_separation_gives_a_midpoint(self):
        r = calibrate.suggest_threshold([0.6, 0.7, 0.9], [0.1, 0.2, 0.3])
        self.assertTrue(r["separable"])
        self.assertEqual(r["threshold"], 0.45)

    def test_overlap_is_reported_not_hidden(self):
        r = calibrate.suggest_threshold([0.2, 0.7], [0.1, 0.4])
        self.assertFalse(r["separable"])
        self.assertGreater(r["threshold"], r["max_out_of_scope"])

    def test_report_end_to_end_with_a_fake_retriever(self):
        in_d = {q: 0.5 for q in calibrate.IN_SCOPE}              # l2 distance 0.5 -> similarity 0.75
        lines = []
        res = calibrate.report(FakeInner(in_d, default=1.8), lambda d: 1 - d / 2, print_fn=lines.append)  # out: 0.1
        self.assertTrue(res["separable"])
        self.assertAlmostEqual(res["threshold"], 0.42, places=2)
        self.assertIn("--min-similarity 0.42", "\n".join(lines))

    def test_report_names_overlapping_questions(self):
        d = {q: 1.7 for q in calibrate.IN_SCOPE[:1]}            # one in-scope question scores only 0.15
        d.update({q: 0.5 for q in calibrate.IN_SCOPE[1:]})
        lines = []
        res = calibrate.report(FakeInner(d, default=1.6), lambda d_: 1 - d_ / 2, print_fn=lines.append)  # out: 0.2
        self.assertFalse(res["separable"])
        self.assertIn(calibrate.IN_SCOPE[0], "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
