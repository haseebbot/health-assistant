"""
consistency.py - how repeatable is the assistant, and how often does the model's summary pass the guard?

  python -m app.rag.consistency --runs 5                   same options as app.rag.chat
  python -m app.rag.consistency --runs 5 --no-llm          the deterministic part only (should be 100%)

Each question is asked --runs times. 'distinct' is the number of different answers produced (1 = perfectly
consistent). With a model attached, the hybrid style keeps every fact identical and only the optional summary
can vary, so this shows how much the model adds noise and how often the guard rejects it.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

from app.rag.chat import add_common_args, build_pipeline

QUESTIONS = [
    "I have skin rash, blackheads and pus-filled pimples. What could be the reason?",
    "I have high fever, chills and sweating",
    "yellow eyes, dark urine and no appetite",
    "burning while urinating and bladder discomfort",
    "I have a skin rash and itching but no fever",
    "tell me about tuberculosis",
    "what precautions should I take for malaria?",
    "how do I prevent piles?",
    "I have chest pain and shortness of breath",
    "I have a cough",
    "what is the capital of France?",
    "how many mg of paracetamol should I take for fever?",
]


def measure(pipe, questions=QUESTIONS, runs: int = 5) -> list[dict]:
    rows = []
    for q in questions:
        answers, modes, secs = [], Counter(), 0.0
        for _ in range(runs):
            t0 = time.perf_counter()
            o = pipe.ask(q)
            secs += time.perf_counter() - t0
            answers.append(o["answer"])
            modes[o["mode"]] += 1
        rows.append({"question": q, "runs": runs, "distinct": len(set(answers)), "modes": dict(modes),
                     "avg_seconds": secs / runs})
    return rows


def report(rows: list[dict], print_fn=print) -> dict:
    print_fn(f"{'distinct':>8}  {'avg s':>6}  question  [modes]")
    for r in rows:
        modes = ", ".join(f"{k}x{v}" for k, v in sorted(r["modes"].items()))
        print_fn(f"{r['distinct']:>8}  {r['avg_seconds']:>6.2f}  {r['question'][:58]}  [{modes}]")
    n = len(rows)
    same = sum(r["distinct"] == 1 for r in rows)
    totals = Counter()
    for r in rows:
        totals.update(r["modes"])
    hybrid = totals["hybrid_summary"] + totals["hybrid_no_summary"]
    summary = {"questions": n, "fully_consistent": same, "modes": dict(totals),
               "summary_accept_rate": (totals["hybrid_summary"] / hybrid) if hybrid else None}
    print_fn(f"\nFully consistent questions: {same}/{n}")
    if hybrid:
        print_fn(f"Model summary accepted by the guard: {totals['hybrid_summary']}/{hybrid} "
                 f"({summary['summary_accept_rate']:.0%})")
    print_fn("All modes: " + ", ".join(f"{k}={v}" for k, v in sorted(totals.items())))
    return summary


def main(argv=None) -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args(argv)
    report(measure(build_pipeline(args), runs=args.runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
