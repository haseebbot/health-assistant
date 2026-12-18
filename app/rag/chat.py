"""
chat.py - interactive assistant that keeps running until you type 'exit'.

  python -m app.rag.chat                          Ollama qwen2.5:3b, hybrid answers, built-in retriever
  python -m app.rag.chat --chroma                 use your ChromaDB + MiniLM retriever (app/rag/retriever.py)
  python -m app.rag.chat --no-llm                 facts only, no model needed
  python -m app.rag.chat --mode verified --debug  only clinician-approved facts, show guard details

Models load ONCE before the loop; each question then takes milliseconds plus the model's generation time.
"""
from __future__ import annotations

import argparse
import sys

from app.rag.core import DEFAULT_DATA
from app.rag.llm_backends import make_backend
from app.rag.pipeline import RAGPipeline, source_label


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--mode", choices=["all", "verified"], default="all")
    ap.add_argument("--model", default="qwen2.5:3b", help="Ollama model name")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama address")
    ap.add_argument("--no-llm", action="store_true", help="show facts only, never call a model")
    ap.add_argument("--style", choices=["hybrid", "llm"], default="hybrid")
    ap.add_argument("--strict-quotes", action="store_true")
    ap.add_argument("--chroma", action="store_true", help="use app/rag/retriever.py (ChromaDB + MiniLM)")
    ap.add_argument("--chroma-metric", choices=["l2", "cosine"], default="l2")
    ap.add_argument("--min-similarity", type=float, default=0.35)
    return ap


def build_pipeline(args) -> RAGPipeline:
    factory = None
    if args.chroma:
        from app.rag.chroma_adapter import ChromaTextRetriever
        from app.rag.retriever import Retriever as ChromaRetriever      # your existing retriever
        inner = ChromaRetriever()
        factory = lambda kb: ChromaTextRetriever(kb, inner, metric=args.chroma_metric,
                                                 min_score=args.min_similarity)
    backend = None if args.no_llm else make_backend("ollama", args.model, args.host)
    return RAGPipeline(args.data_dir, mode=args.mode, backend=backend, style=args.style,
                       strict_quotes=args.strict_quotes, text_retriever=factory)


def main(argv=None, input_fn=input, print_fn=print) -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--debug", action="store_true", help="show mode, attempts and guard violations")
    args = ap.parse_args(argv)
    pipe = build_pipeline(args)
    print_fn("Medico assistant ready. Type 'exit' to quit.")
    while True:
        try:
            q = input_fn("\nDescribe your symptoms or ask a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print_fn("")
            break
        if q.lower() in {"exit", "quit", "q"}:
            break
        if not q:
            continue
        o = pipe.ask(q)
        print_fn("\n" + o["answer"])
        if o["sources"]:
            print_fn("\nSources: " + "; ".join(source_label(s, pipe.kb) for s in o["sources"]))
        if args.debug:
            print_fn(f"[mode={o['mode']} attempts={o['attempts']}]")
            for v in o["guard_violations"]:
                print_fn(f"  guard: {v}")
    print_fn("Goodbye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
