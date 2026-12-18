"""
guard.py - checks an LLM answer against the evidence it was given BEFORE the user sees it.

An answer passes only if ALL of these hold:
  1. it cites at least one evidence block, and every citation id really was in the evidence
  2. every condition it names appears in the evidence
  3. every symptom it names appears in the evidence (or in the user's own message)
  4. every number (dose, duration, count) appears in the evidence or the user's message
  5. it makes no diagnostic statement ("you have <condition>")
  6. every substantive sentence is cited, and its content words are mostly found in the cited evidence
  7. (strict_quotes=True) every sentence is a verbatim copy of its cited evidence - this closes the paraphrase gap

In the default mode this is a heuristic filter: it catches invented entities, numbers, uncited claims and
unsupported wording, but NOT a false statement that merely recombines words from the evidence (e.g. "Malaria is
caused by chills"). strict_quotes=True removes that gap, because nothing can be paraphrased. Either way the
evidence itself must be accurate (see the kb_tools.py review workflow).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.rag.core import NameDetector, SymptomExtractor

CITE_RE = re.compile(r"\[([a-z_]+::[A-Za-z0-9_]+)\]")
LIST_MARK_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*\u2022])\s+")
TRAILING_CITES_RE = re.compile(r"([.!?])\s*((?:\[[a-z_]+::[A-Za-z0-9_]+\]\s*)+)")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
EXEMPT_RE = re.compile(r"\b(healthcare professional|medical advice|cannot diagnose|can't diagnose|not a diagnosis|"
                       r"consult|see a doctor|seek (?:medical|emergency)|emergency)\b", re.I)
DIAG_RE = re.compile(r"\byou (?:definitely |certainly |probably |likely |clearly )?"
                     r"(?:have|are suffering from|suffer from|are diagnosed with|got)\b", re.I)
STOP = set("""this that with from have been also which these those their there where when while such than then into
about dataset condition conditions symptom symptoms listed lists list associated include includes including appear
appears common commonly mentioned matches match matching closest resemble resembles similar information provided
data according suggests suggest mention mentions several other more most some many precautions precaution
suggestions suggestion steps following recommended recommend your you're based evidence reported consistently
only would could should might may can will here them they what does doing being very just like each both""".split())


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip(" .;:!?")


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def content_tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z]{4,}", text.lower()) if t not in STOP]


@dataclass
class GuardReport:
    passed: bool
    violations: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)


class HallucinationGuard:
    def __init__(self, kb, extractor: SymptomExtractor, names: NameDetector, min_support: float = 0.6,
                 strict_quotes: bool = False):
        self.kb, self.ext, self.names, self.min_support = kb, extractor, names, min_support
        self.strict_quotes = strict_quotes

    def check(self, answer: str, query: str, evidence: dict[str, str], user_symptoms: set[str]) -> GuardReport:
        v: list[str] = []
        cited = CITE_RE.findall(answer)
        if not answer.strip():
            return GuardReport(False, ["empty answer"])
        if not cited:
            v.append("no citations: every factual sentence must end with an evidence id like [disease_overview::D001]")
        for c in dict.fromkeys(cited):
            if c not in evidence:
                v.append(f"citation {c} is not in the evidence")

        plain = LIST_MARK_RE.sub("", CITE_RE.sub("", answer))
        ev_all = "\n".join(evidence.values())

        # 2. conditions named must exist in the evidence
        ev_diseases = set(self.names.detect(ev_all))
        for did in self.names.detect(plain):
            if did not in ev_diseases:
                v.append(f"names a condition that is not in the evidence: {self.kb.disease_name.get(did, did)}")

        # 3. symptoms named must exist in the evidence or the user's message
        ev_symptoms = {m.symptom for m in self.ext.extract(ev_all) if m.kind != "weak"} | set(user_symptoms)
        for m in self.ext.extract(plain):
            if m.kind != "weak" and m.symptom not in ev_symptoms:
                v.append(f"names a symptom that is not in the evidence: {self.kb.symptom_display[m.symptom]}")

        # 4. numbers (doses, durations, counts) must come from the evidence or the question
        ok_nums = set(re.findall(r"\d+(?:\.\d+)?", ev_all + " " + query))
        for n in dict.fromkeys(re.findall(r"\d+(?:\.\d+)?", plain)):
            if n not in ok_nums:
                v.append(f"number not found in the evidence: {n}")

        # 5. no diagnostic statements
        for s in SENT_SPLIT_RE.split(plain):
            if DIAG_RE.search(s) and self.names.detect(s):
                v.append(f"diagnostic statement: '{s.strip()[:80]}'")

        # 6. per-sentence citation, entity grounding and lexical support
        q_tokens = set(content_tokens(query))
        normalised = TRAILING_CITES_RE.sub(lambda m: " " + m.group(2).strip() + m.group(1) + " ", answer)
        for raw in SENT_SPLIT_RE.split(normalised):
            sent = raw.strip()
            if not sent:
                continue
            body = LIST_MARK_RE.sub("", CITE_RE.sub("", sent))
            toks = content_tokens(body)
            ids = [c for c in CITE_RE.findall(sent) if c in evidence]
            has_entity = bool(self.names.detect(body)) or any(m.kind != "weak" for m in self.ext.extract(body))
            if (EXEMPT_RE.search(body) and not has_entity) or (len(toks) < 3 and not ids):
                continue
            if not ids:
                v.append(f"uncited sentence: '{body.strip()[:80]}'")
                continue
            cited_text = "\n".join(evidence[c] for c in ids)
            cited_diseases = set(self.names.detect(cited_text))
            for did in self.names.detect(body):
                if did not in cited_diseases:
                    v.append(f"sentence names {self.kb.disease_name.get(did, did)} but the evidence it cites "
                             f"does not mention it: '{body.strip()[:60]}'")
            cited_syms = {m.symptom for m in self.ext.extract(cited_text) if m.kind != "weak"} | set(user_symptoms)
            for m in self.ext.extract(body):
                if m.kind != "weak" and m.symptom not in cited_syms:
                    v.append(f"sentence names symptom '{self.kb.symptom_display[m.symptom]}' but the evidence it "
                             f"cites does not mention it: '{body.strip()[:60]}'")
            if self.strict_quotes and _norm(body) not in _norm(cited_text):
                v.append(f"not a verbatim copy of its cited evidence (strict mode): '{body.strip()[:70]}'")
                continue
            support = set(q_tokens)
            for c in ids:
                support |= set(content_tokens(evidence[c]))
            frac = sum(t in support for t in toks) / len(toks)
            if len(toks) >= 3 and frac < self.min_support:
                missing = sorted({t for t in toks if t not in support})[:5]
                v.append(f"sentence not supported by its cited evidence ({frac:.0%}): '{body.strip()[:70]}' "
                         f"unsupported words: {', '.join(missing)}")
        return GuardReport(not v, list(dict.fromkeys(v)), list(dict.fromkeys(cited)))
