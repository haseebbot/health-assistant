#!/usr/bin/env python3
"""
pipeline.py - end-to-end RAG with an open-source LLM and anti-hallucination controls.

  question -> understand -> retrieve -> [safety] -> LLM (evidence only) -> GUARD -> answer
                                              refuse early if no evidence   \\-> retry once -> deterministic fallback

Worst case is never a made-up answer: if the LLM is unreachable or fails the guard twice, the user gets the
extractive answer that is assembled directly from the knowledge base.

  python -m app.rag.pipeline ask "I have high fever, chills and sweating"                       (no LLM)
  python -m app.rag.pipeline ask "what precautions for malaria?" --backend ollama --model llama3.1:8b
  python -m app.rag.pipeline ask "..." --backend openai --base-url http://localhost:8080/v1     (llama.cpp / vLLM / LM Studio)
  python -m app.rag.pipeline ask "..." --mode verified                                          (only clinician-approved facts)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from app.kb import kb_tools
from app.rag.core import (DEFAULT_DATA, DISCLAIMER, KnowledgeBase, Retrieval, Retriever, build_context,
                  extractive_answer, safety_notices)
from app.rag.guard import CITE_RE, HallucinationGuard
from app.rag.llm_backends import LLMBackend, LLMError, make_backend

SYSTEM_PROMPT = """You are a careful health-information assistant. You can only use the <evidence> blocks you are given.

RULES
1. Use ONLY facts written in <evidence>. Never add facts from your own knowledge.
2. End every factual sentence with the id of the evidence block that supports it, in square brackets,
   for example: In this dataset, <Condition> lists <symptom A> and <symptom B> [disease_symptoms::<ID>].
   Copy ids exactly as written in the evidence.
3. Do not name any condition or symptom that does not appear in the evidence.
4. Do not give doses, drug names, numbers, durations or timelines unless they are written in the evidence.
5. Never diagnose and never say "you have <condition>". Say that conditions in this dataset resemble the symptoms.
6. If the evidence does not answer the question, reply with exactly: INSUFFICIENT_EVIDENCE
7. Be brief (at most 120 words) and use plain language. Do not repeat safety warnings or disclaimers; they are added automatically.
8. Never say how severe or advanced the user's condition is."""

HYBRID_SYSTEM = """You are a careful health-information assistant. You can only use the <evidence> blocks you are given.
Write a SHORT plain-language summary: at most 2 sentences and 50 words.

RULES
1. Use ONLY facts written in <evidence>.
2. End every sentence with the id of the evidence block that supports it, in square brackets, for example
   [disease_overview::<ID>]. Copy ids exactly as written.
3. Do not name any condition or symptom that does not appear in the evidence. Do not give numbers, doses,
   durations or drug names.
4. Never diagnose: say the symptoms "resemble" a condition in this dataset. Never say how severe the user's
   condition is.
5. Do not list symptoms or precautions: they are shown separately.
6. If the evidence does not support a summary, reply with exactly: INSUFFICIENT_EVIDENCE"""

SEVERITY_RE = re.compile(r"\s*\(severity \d+\)")
MAX_SUMMARY_CHARS = 600

STRICT_ADDENDUM = """
STRICT MODE: write ONLY sentences that are copied word for word from a single evidence block. Do not paraphrase,
combine or reword. You may leave out lines you do not need. Put the evidence id after each copied sentence."""

MAX_EVIDENCE_CHARS = 7000


def strip_severity(text: str) -> str:
    """Severity weights are fixed per-symptom reference numbers, not a grade of the user's condition.
    A small model turns them into claims like 'a moderate case', so the LLM never sees them."""
    text = SEVERITY_RE.sub("", text)
    return "\n".join(l for l in text.split("\n") if not l.startswith(("Severity scale:", "Severity weight:")))


def build_evidence(r: Retrieval, kb: KnowledgeBase) -> dict[str, str]:
    ev: dict[str, str] = {}
    used = 0
    for doc, _ in r.docs:
        text = strip_severity(doc["text"])
        if doc["metadata"].get("needs_clinical_review"):
            text += "\n(Note: some items in this list are unverified and need clinical review.)"
        if used + len(text) > MAX_EVIDENCE_CHARS:
            break
        ev[doc["id"]] = text
        used += len(text)
    pos = [m for m in r.matches if not m.negated and m.kind != "weak"] or [m for m in r.matches if not m.negated]
    if pos and r.candidates:
        disp = kb.symptom_display
        lines = ["User symptoms recognised: " + ", ".join(disp[m.symptom] for m in pos) + "."]
        neg = [disp[m.symptom] for m in r.matches if m.negated]
        if neg:
            lines.append("Symptoms the user says they do not have: " + ", ".join(neg) + ".")
        lines.append("Closest conditions in this dataset, best match first: " + "; ".join(
            f"{c.disease} (matching symptoms: {', '.join(disp[s] for s in c.matched)})" for c in r.candidates) + ".")
        ev["analysis::match"] = "\n".join(lines)
    return ev


def build_user_prompt(query: str, evidence: dict[str, str], feedback: list[str] | None = None) -> str:
    blocks = "\n\n".join(f"[{i}]\n{t}" for i, t in evidence.items())
    p = f"<evidence>\n{blocks}\n</evidence>\n\n<question>\n{query}\n</question>"
    if feedback:
        p += ("\n\nYour previous answer was rejected for these reasons:\n- " + "\n- ".join(feedback[:6]) +
              "\nWrite a new answer that fixes every point. Use only the evidence and cite it.")
    return p


def source_label(doc_id: str, kb: KnowledgeBase) -> str:
    if doc_id == "analysis::match":
        return "symptom matching"
    d = kb.doc_by_id.get(doc_id)
    if not d:
        return doc_id
    m = d["metadata"]
    kind = m["doc_type"].replace("disease_", "")
    return f"{m.get('disease') or m.get('symptom')} ({kind})"


class RAGPipeline:
    def __init__(self, data_dir=DEFAULT_DATA, *, mode: str = "all", backend: LLMBackend | None = None,
                 max_retries: int = 1, text_backend: str = "tfidf", strict_quotes: bool = False,
                 style: str = "llm", text_retriever=None):
        """style="llm": the model writes the whole answer (guarded). style="hybrid": every fact comes from code and
        the model may add one short verified summary. text_retriever: object, or factory kb -> object."""
        assert style in ("llm", "hybrid"), "style must be 'llm' or 'hybrid'"
        self.kb = KnowledgeBase(data_dir, mode=mode)
        tr = text_retriever(self.kb) if callable(text_retriever) else text_retriever
        self.retriever = Retriever(self.kb, text_backend, text_retriever=tr)
        self.style = style
        self.guard = HallucinationGuard(self.kb, self.retriever.extractor, self.retriever.names,
                                        strict_quotes=strict_quotes)
        self.backend, self.max_retries, self.strict_quotes = backend, max_retries, strict_quotes
        self.system_prompt = SYSTEM_PROMPT + (STRICT_ADDENDUM if strict_quotes else "")
        self.version = kb_tools.data_hash(Path(data_dir))

    # ------------------------------------------------------------------ helpers
    def _status_note(self) -> str:
        c = self.kb.coverage
        if self.kb.mode == "verified":
            return f"Uses only clinician-verified facts (data version {self.version})."
        if c["verified_pct"] < 100:
            return f"Dataset status: not fully clinician-verified ({c['verified_pct']}% of facts reviewed)."
        return ""

    def _compose(self, r: Retrieval, body: str, cited: list[str], evidence: dict[str, str]) -> str:
        parts = [f"**Safety notice:** {n}" for n in safety_notices(r, self.kb)]
        body = re.sub(r"\s+([.,;:])", r"\1", CITE_RE.sub("", body)).strip()
        parts.append(body)
        if r.low_information:
            parts.append("Only one symptom was recognised, so any match is very uncertain. "
                         "Please describe any other symptoms you have.")
        if any("need clinical review" in evidence.get(c, "") for c in cited):
            parts.append("Note: some of the precaution suggestions are unverified and need clinical review.")
        if cited:
            parts.append("Sources: " + "; ".join(dict.fromkeys(source_label(c, self.kb) for c in cited)))
        note = self._status_note()
        if note:
            parts.append(f"_{note}_")
        parts.append(f"_{DISCLAIMER}_")
        return "\n\n".join(parts)

    def _refusal(self, r: Retrieval) -> str:
        msg = ("No clinician-verified content is available for this question yet." if self.kb.empty
               else "I do not have enough reliable information in this dataset to answer that. "
                    "Try naming a condition or describing your symptoms.")
        parts = [f"**Safety notice:** {n}" for n in safety_notices(r, self.kb)] + [msg]
        if self._status_note():
            parts.append(f"_{self._status_note()}_")
        parts.append(f"_{DISCLAIMER}_")
        return "\n\n".join(parts)

    def _fallback(self, r: Retrieval, summary: str | None = None) -> str:
        a = extractive_answer(r, self.kb, summary=summary)
        return a + (f"\n\n_{self._status_note()}_" if self._status_note() else "")

    def _summary(self, query, evidence, user_syms, out) -> str | None:
        """One short summary that must pass the guard; None means: show the facts without a summary."""
        feedback = None
        for attempt in range(1, self.max_retries + 2):
            out["attempts"] = attempt
            try:
                raw = self.backend.generate(HYBRID_SYSTEM + (STRICT_ADDENDUM if self.strict_quotes else ""),
                                            build_user_prompt(query, evidence, feedback),
                                            temperature=0.0, max_tokens=120)
            except LLMError as e:
                out["guard_violations"].append(f"LLM error: {e}")
                return None
            if "INSUFFICIENT_EVIDENCE" in raw:
                return None
            rep = self.guard.check(raw, query, evidence, user_syms)
            violations = list(rep.violations)
            if len(raw) > MAX_SUMMARY_CHARS:
                violations.append(f"summary is too long ({len(raw)} characters, limit {MAX_SUMMARY_CHARS})")
            if rep.passed and not violations:
                out["citations"] = rep.citations
                return re.sub(r"\s+([.,;:])", r"\1", CITE_RE.sub("", raw)).strip()
            out["guard_violations"] = violations
            feedback = violations
        return None

    # ------------------------------------------------------------------ main entry
    def ask(self, query: str) -> dict:
        kb = self.kb
        r = self.retriever.retrieve(query)
        out = {"query": query, "mode": "", "answer": "", "safety": r.safety, "attempts": 0,
               "guard_violations": [], "citations": [],
               "symptoms": [(m.symptom, m.kind, m.negated) for m in r.matches],
               "candidates": [(c.disease, c.score) for c in r.candidates],
               "sources": [d["id"] for d, _ in r.docs], "kb_mode": kb.mode, "data_version": self.version}

        def done(mode, answer, ev=None):
            out.update(mode=mode, answer=answer, context=build_context(r, kb))
            return out

        if "SELF_HARM" in r.safety:
            return done("safety_only", extractive_answer(r, kb))
        if not r.found_anything or not r.docs:
            return done("refusal", self._refusal(r))
        if self.backend is None:
            return done("extractive", self._fallback(r))

        evidence = build_evidence(r, kb)
        user_syms = {m.symptom for m in r.matches}
        if self.style == "hybrid":
            summary = self._summary(query, evidence, user_syms, out)
            return done("hybrid_summary" if summary else "hybrid_no_summary", self._fallback(r, summary))
        feedback: list[str] | None = None
        for attempt in range(1, self.max_retries + 2):
            out["attempts"] = attempt
            try:
                raw = self.backend.generate(self.system_prompt, build_user_prompt(query, evidence, feedback),
                                            temperature=0.0, max_tokens=350)
            except LLMError as e:
                out["guard_violations"].append(f"LLM error: {e}")
                return done("fallback_llm_error", self._fallback(r))
            if "INSUFFICIENT_EVIDENCE" in raw:
                return done("refusal_by_model", self._refusal(r))
            rep = self.guard.check(raw, query, evidence, user_syms)
            if rep.passed:
                out["citations"] = rep.citations
                return done("llm_guarded", self._compose(r, raw, rep.citations, evidence))
            out["guard_violations"] = rep.violations
            feedback = rep.violations
        return done("fallback_guard", self._fallback(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--mode", choices=["all", "verified"], default="all")
    ap.add_argument("--backend", choices=["none", "ollama", "openai", "hf"], default="none")
    ap.add_argument("--model"); ap.add_argument("--base-url")
    ap.add_argument("--style", choices=["llm", "hybrid"], default="llm")
    ap.add_argument("--strict-quotes", action="store_true",
                    help="LLM may only copy evidence sentences verbatim (safest, less fluent)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("query")
    a.add_argument("--json", action="store_true"); a.add_argument("--show-context", action="store_true")
    sub.add_parser("chat")
    args = ap.parse_args()
    pipe = RAGPipeline(args.data_dir, mode=args.mode, backend=make_backend(args.backend, args.model, args.base_url),
                       strict_quotes=args.strict_quotes, style=args.style)
    if args.cmd == "ask":
        o = pipe.ask(args.query)
        if args.json:
            print(json.dumps(o, indent=2, ensure_ascii=False, default=str))
        else:
            print(o["answer"])
            print(f"\n[mode={o['mode']} attempts={o['attempts']} kb={o['kb_mode']}]")
            if o["guard_violations"]:
                print("guard violations:", *o["guard_violations"], sep="\n  - ")
            if args.show_context:
                print("\n--- CONTEXT ---\n" + o["context"])
    else:
        print("Type a question (empty line to quit).")
        while (q := input("> ").strip()):
            o = pipe.ask(q)
            print(o["answer"] + f"\n[mode={o['mode']}]\n")


if __name__ == "__main__":
    main()
