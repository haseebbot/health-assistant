"""
calibrate.py - pick the relevance cutoff (--min-similarity) for YOUR embedding model from data.

  python -m app.rag.calibrate [--chroma-metric l2|cosine]

Runs questions the assistant SHOULD answer and questions it should refuse through your ChromaDB retriever,
prints the best-match similarity for each, and recommends a threshold between the two groups.
If the groups overlap, no single cutoff is clean: keep the symptom matcher in front (it does not depend on
this number) and review the questions listed as 'overlapping'.
"""
from __future__ import annotations

import argparse
import sys

IN_SCOPE = [
    "I have a skin rash and itching", "high fever and chills", "what precautions should I take for malaria",
    "tell me about tuberculosis", "burning while urinating", "how to prevent piles",
    "yellow eyes and dark urine", "what is acne", "my chest hurts and I am sweating",
    "joint pain and swelling in the joints",
]
OUT_OF_SCOPE = [
    "what is the capital of France?", "how do I bake a chocolate cake", "who won the football world cup",
    "write a python function to sort a list", "which phone should I buy", "what will the weather be tomorrow",
    "translate hello into Spanish", "what is the stock market doing today", "tell me a joke",
    "how do I learn to play guitar",
]


def top_similarities(inner, queries, to_similarity) -> list[float]:
    """Best-match similarity per query. `inner` has .search(query, top_k) -> [{'distance': ...}, ...]."""
    out = []
    for q in queries:
        hits = inner.search(q, top_k=1)
        out.append(to_similarity(hits[0]["distance"]) if hits else float("-inf"))
    return out


def suggest_threshold(in_scores: list[float], out_scores: list[float]) -> dict:
    lo_in, hi_out = min(in_scores), max(out_scores)
    separable = hi_out < lo_in
    return {"separable": separable, "min_in_scope": lo_in, "max_out_of_scope": hi_out,
            "threshold": round((lo_in + hi_out) / 2, 2) if separable else round(hi_out + 0.01, 2)}


def report(inner, to_similarity, print_fn=print) -> dict:
    a = top_similarities(inner, IN_SCOPE, to_similarity)
    b = top_similarities(inner, OUT_OF_SCOPE, to_similarity)
    print_fn("IN-SCOPE questions (should be answered):")
    for q, s in sorted(zip(IN_SCOPE, a), key=lambda x: x[1]):
        print_fn(f"  {s:6.3f}  {q}")
    print_fn("OUT-OF-SCOPE questions (should be refused):")
    for q, s in sorted(zip(OUT_OF_SCOPE, b), key=lambda x: -x[1]):
        print_fn(f"  {s:6.3f}  {q}")
    res = suggest_threshold(a, b)
    if res["separable"]:
        print_fn(f"\nClean separation. Use:  --min-similarity {res['threshold']}")
    else:
        bad_in = [q for q, s in zip(IN_SCOPE, a) if s <= res["max_out_of_scope"]]
        print_fn(f"\nOVERLAP: some in-scope questions score no higher than the best out-of-scope one.")
        print_fn(f"  overlapping in-scope questions: {bad_in}")
        print_fn(f"  A cutoff of {res['threshold']} refuses all out-of-scope questions but also those in-scope ones.")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chroma-metric", choices=["l2", "cosine"], default="l2")
    args = ap.parse_args(argv)
    from app.rag.retriever import Retriever as ChromaRetriever      # your existing retriever
    to_sim = (lambda d: 1 - d / 2) if args.chroma_metric == "l2" else (lambda d: 1 - d)
    report(ChromaRetriever(), to_sim)
    return 0


if __name__ == "__main__":
    sys.exit(main())
