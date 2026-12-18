"""The interactive loop and the consistency report."""
import unittest

from app.rag import chat, consistency
from tests.common import faithful, make


def scripted(lines):
    it = iter(lines)
    return lambda prompt="": next(it)


class TestChatLoop(unittest.TestCase):
    def run_chat(self, lines, extra=()):
        out = []
        code = chat.main(["--no-llm", *extra], input_fn=scripted(lines), print_fn=out.append)
        return code, "\n".join(out)

    def test_keeps_answering_until_exit(self):
        code, text = self.run_chat(["tell me about acne", "", "I have chest pain", "tell me about malaria", "exit"])
        self.assertEqual(code, 0)
        for expected in ("Acne", "emergency", "Malaria", "Goodbye"):
            self.assertIn(expected, text)

    def test_ctrl_d_ends_cleanly(self):
        def eof(prompt=""):
            raise EOFError
        out = []
        self.assertEqual(chat.main(["--no-llm"], input_fn=eof, print_fn=out.append), 0)

    def test_model_unreachable_does_not_crash_the_loop(self):
        out = []
        code = chat.main(["--host", "http://127.0.0.1:9", "--debug"],
                         input_fn=scripted(["tell me about acne", "tell me about malaria", "exit"]), print_fn=out.append)
        text = "\n".join(out)
        self.assertEqual(code, 0)
        self.assertIn("Acne", text)
        self.assertIn("Malaria", text)
        self.assertIn("LLM error", text)

    def test_sources_are_listed(self):
        _, text = self.run_chat(["tell me about acne", "exit"])
        self.assertIn("Sources: Acne (overview)", text)


class TestConsistency(unittest.TestCase):
    QS = ["I have skin rash, blackheads and pus-filled pimples", "tell me about acne"]

    def test_deterministic_pipeline_is_fully_consistent(self):
        pipe, _ = make()
        rows = consistency.measure(pipe, self.QS, runs=3)
        self.assertTrue(all(r["distinct"] == 1 for r in rows))

    def test_a_random_model_is_detected_as_inconsistent(self):
        import itertools
        counter = itertools.count()
        def noisy(s, u, n):
            return f"In this dataset, Acne lists {['skin rash', 'blackheads', 'scarring'][next(counter) % 3]} [disease_symptoms::D001]."
        pipe, _ = make(noisy, style="hybrid")
        rows = consistency.measure(pipe, self.QS[:1], runs=3)
        self.assertGreater(rows[0]["distinct"], 1)
        summary = consistency.report(rows, print_fn=lambda *_: None)
        self.assertEqual(summary["fully_consistent"], 0)
        self.assertEqual(summary["summary_accept_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
