#!/usr/bin/env python3
"""
core.py - knowledge base, query understanding and retrieval (no LLM in this module).

KnowledgeBase loads the governed tables (kb_tools.load_tables) and derives the RAG documents from them.
mode="verified" serves only clinician-approved facts; mode="all" serves everything not rejected.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from app.kb import kb_tools

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path(os.environ.get("ASSISTANT_DATA_DIR") or PROJECT_ROOT / "data" / "processed")
if not DEFAULT_DATA.is_absolute():
    DEFAULT_DATA = PROJECT_ROOT / DEFAULT_DATA
DISCLAIMER = ("This information comes from a small educational dataset. It is not medical advice "
              "and cannot diagnose anything. Please consult a qualified healthcare professional.")

# --------------------------------------------------------------------------------------
# 1. Knowledge base
# --------------------------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self, data_dir: str | Path = DEFAULT_DATA, *, edges: pd.DataFrame | None = None,
                 mode: str = "all"):          # keyword-only: a positional slip must never disable verified mode
        self.mode, self.data_dir = mode, Path(data_dir)
        t = kb_tools.load_tables(self.data_dir, mode)
        self.diseases, self.symptoms = t["diseases"], t["symptoms"]
        self.precautions = t["precautions"]
        self.docs = kb_tools.build_documents(t["diseases"], t["symptoms"], t["edges"], t["precautions"])
        self.edges = t["edges"] if edges is None else edges      # override only used for leak-free evaluation
        self.doc_by_id = {x["id"]: x for x in self.docs}
        self.disease_name = dict(zip(self.diseases.disease_id, self.diseases.disease))
        self.symptom_display = dict(zip(self.symptoms.symptom, self.symptoms.display_name))
        self.symptom_severity = dict(zip(self.symptoms.symptom, self.symptoms.severity_weight))
        self.risk_factors = set(self.symptoms.loc[self.symptoms.feature_type != "symptom", "symptom"])
        self.coverage = kb_tools.coverage(self.data_dir)["_overall"]

    @property
    def empty(self) -> bool:
        return not self.docs

    def disease_doc(self, kind: str, disease_id: str):
        return self.doc_by_id.get(f"disease_{kind}::{disease_id}")


def edges_from_binary(ml_df: pd.DataFrame, symptoms: pd.DataFrame, split: str | None = "train") -> pd.DataFrame:
    """Rebuild disease-symptom edges from the binary matrix (used for leak-free evaluation)."""
    df = ml_df if split is None else ml_df[ml_df.split == split]
    sev = dict(zip(symptoms.symptom, symptoms.severity_weight))
    rows = []
    for (did, name), g in df.groupby(["disease_id", "disease"]):
        for s in symptoms.symptom:
            k = int(g[s].sum())
            if k:
                rows.append({"disease_id": did, "disease": name, "symptom": s, "severity_weight": sev[s],
                             "support_ratio": k / len(g)})
    return pd.DataFrame(rows)

# --------------------------------------------------------------------------------------
# 2a. Symptom extraction from free text
# --------------------------------------------------------------------------------------
# Everyday wording -> dataset symptom (validated against the KB at start-up)
SYNONYMS = {
    "throwing up": "vomiting", "threw up": "vomiting", "tired": "fatigue", "tiredness": "fatigue",
    "exhausted": "fatigue", "stomach ache": "stomach_pain", "tummy ache": "stomach_pain",
    "tummy pain": "stomach_pain", "shortness of breath": "breathlessness",
    "short of breath": "breathlessness", "difficulty breathing": "breathlessness",
    "trouble breathing": "breathlessness", "diarrhea": "diarrhoea", "loose motions": "diarrhoea",
    "loose stools": "diarrhoea", "sore throat": "throat_irritation", "stuffy nose": "congestion",
    "blocked nose": "congestion", "burning urination": "burning_micturition",
    "burning while urinating": "burning_micturition", "painful urination": "burning_micturition",
    "frequent urination": "polyuria", "rash": "skin_rash", "itchy": "itching", "itch": "itching",
    "yellow eyes": "yellowing_of_eyes", "yellow skin": "yellowish_skin", "lightheaded": "dizziness",
    "light headed": "dizziness", "vertigo": "spinning_movements", "racing heart": "fast_heart_rate",
    "heart racing": "fast_heart_rate", "blood in stool": "bloody_stool", "coughing blood": "blood_in_sputum",
    "coughing up blood": "blood_in_sputum", "confusion": "altered_sensorium", "confused": "altered_sensorium",
    "sweaty": "sweating", "night sweats": "sweating", "no appetite": "loss_of_appetite",
    "body ache": "muscle_pain", "body aches": "muscle_pain", "sore muscles": "muscle_pain",
    "joint ache": "joint_pain", "high temperature": "high_fever", "feeling sick": "nausea",
    "nauseous": "nausea", "sneezing": "continuous_sneezing", "constipated": "constipation",
    "acid reflux": "acidity", "heartburn": "acidity", "pimples": "pus_filled_pimples",
    "blurry vision": "blurred_and_distorted_vision", "neck stiffness": "stiff_neck",
    "swollen glands": "swelled_lymph_nodes", "depressed": "depression", "anxious": "anxiety",
    "moody": "mood_swings", "bruises": "bruising", "puffy face": "puffy_face_and_eyes",
    "gas": "passage_of_gases", "runny nose": "runny_nose", "dizzy": "dizziness",
}
NEG_CUES = {"no", "not", "without", "never", "dont", "didnt", "denies", "deny", "nor", "free"}
SCOPE_BREAKERS = {"but", "however", "although", "though", "except"}
GENERIC_TOKENS = {"pain", "loss", "skin", "body", "blood", "urine", "face", "eyes", "swelling", "weak",
                  "feel", "with", "from", "have", "having", "been", "that", "this", "very", "some"}
KIND_PRIORITY = {"exact": 0, "synonym": 1, "fuzzy": 2, "weak": 3}
KIND_CONF = {"exact": 1.0, "synonym": 1.0, "fuzzy": 0.9, "weak": 0.5}


def tokenize(text: str) -> list[str]:
    text = re.sub(r"[\u2019']", "", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", text).split()


@dataclass
class SymptomMatch:
    symptom: str
    kind: str            # exact | synonym | fuzzy | weak
    text: str
    negated: bool = False

    @property
    def confidence(self) -> float:
        return KIND_CONF[self.kind]


class SymptomExtractor:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        known = set(kb.symptoms.symptom)
        bad = {v for v in SYNONYMS.values() if v not in known}
        assert not bad, f"SYNONYMS point to unknown symptoms: {bad}"
        self.table: dict[tuple, tuple[str, str]] = {}
        for sym, disp in kb.symptom_display.items():
            self.table[tuple(tokenize(disp))] = (sym, "exact")
        for phrase, sym in SYNONYMS.items():
            self.table.setdefault(tuple(tokenize(phrase)), (sym, "synonym"))
        self.token_to_syms: dict[str, set[str]] = {}
        for sym, disp in kb.symptom_display.items():
            for t in tokenize(disp):
                if len(t) >= 4 and t not in GENERIC_TOKENS:
                    self.token_to_syms.setdefault(t, set()).add(sym)
        self.max_n = max(len(k) for k in self.table)
        # typo tolerance index: phrases grouped by word count; results cached per distinct text window
        self.fuzzy_by_len: dict[int, list[tuple[str, str]]] = {}
        for phrase, (sym, _) in self.table.items():
            self.fuzzy_by_len.setdefault(len(phrase), []).append((" ".join(phrase), sym))
        self._fuzzy_cache: dict[str, list[str]] = {}

    FUZZY_MIN = 0.86

    def _fuzzy(self, joined: str) -> list[str]:
        """Symptoms whose name is within edit-similarity FUZZY_MIN of this text window.
        Prefilters by first letter and length bound (typos rarely change the first letter), and caches."""
        hit = self._fuzzy_cache.get(joined)
        if hit is None:
            hit, L = [], len(joined)
            sm = SequenceMatcher(None)
            sm.set_seq2(joined)
            for s, sym in self.fuzzy_by_len.get(joined.count(" ") + 1, ()):
                if s[0] != joined[0] or 2 * min(L, len(s)) / (L + len(s)) < self.FUZZY_MIN:
                    continue
                sm.set_seq1(s)
                if sm.quick_ratio() >= self.FUZZY_MIN and sm.ratio() >= self.FUZZY_MIN:
                    hit.append(sym)
            self._fuzzy_cache[joined] = hit
        return hit

    def _negated(self, toks: list[str], start: int) -> bool:
        for t in reversed(toks[max(0, start - 4):start]):
            if t in SCOPE_BREAKERS:
                return False
            if t in NEG_CUES:
                return True
        return False

    def extract(self, text: str) -> list[SymptomMatch]:
        toks = tokenize(text)
        cands = []   # (start, end, symptom, kind)
        for n in range(1, self.max_n + 1):
            for i in range(len(toks) - n + 1):
                w = tuple(toks[i:i + n])
                if w in self.table:
                    sym, kind = self.table[w]
                    cands.append((i, i + n, sym, kind))
                    continue
                joined = " ".join(w)
                if len(joined) >= 6:    # typo tolerance (e.g. 'vomitting', 'headach')
                    for sym in self._fuzzy(joined):
                        cands.append((i, i + n, sym, "fuzzy"))
        cands.sort(key=lambda c: (-(c[1] - c[0]), KIND_PRIORITY[c[3]], c[0]))
        covered, chosen = set(), []
        for s, e, sym, kind in cands:
            if covered & set(range(s, e)):
                continue
            covered |= set(range(s, e))
            chosen.append((s, e, sym, kind))
        for i, t in enumerate(toks):          # weak stage: a lone word like 'fever'
            if i in covered or t not in self.token_to_syms or len(self.token_to_syms[t]) > 6:
                continue
            for sym in sorted(self.token_to_syms[t]):
                chosen.append((i, i + 1, sym, "weak"))
        best: dict[str, SymptomMatch] = {}
        for s, e, sym, kind in sorted(chosen):
            m = SymptomMatch(sym, kind, " ".join(toks[s:e]), self._negated(toks, s))
            old = best.get(sym)
            if old is None or (old.negated and not m.negated) or \
               (old.negated == m.negated and KIND_PRIORITY[m.kind] < KIND_PRIORITY[old.kind]):
                best[sym] = m
        return list(best.values())

# --------------------------------------------------------------------------------------
# 2b. Disease-name detection
# --------------------------------------------------------------------------------------
class NameDetector:
    def __init__(self, kb: KnowledgeBase):
        self.table: dict[tuple, list[tuple[str, str | None]]] = {}   # phrase -> [(disease_id, required acronym)]
        for r in kb.diseases.itertuples():
            names = {r.disease} | {a for a in r.aliases.split("|") if a} | \
                    {a for a in r.original_names.split("|") if a}
            for nm in names:
                toks = tuple(tokenize(re.sub(r"\(.*?\)", "", nm))) or tuple(tokenize(nm))
                if not toks:
                    continue
                acronym = nm if (len(nm) <= 4 and nm.isupper()) else None
                if len(" ".join(toks)) <= 3 and acronym is None:
                    continue    # ignore 2-3 letter aliases unless written as an upper-case acronym (TB, UTI)
                self.table.setdefault(toks, []).append((r.disease_id, acronym))
        self.lengths = sorted({len(k) for k in self.table}, reverse=True)

    def detect(self, text: str) -> list[str]:
        """Disease ids named in text, longest names first, in order of appearance."""
        toks = tokenize(text)
        found, used = [], set()
        for n in self.lengths:
            for i in range(len(toks) - n + 1):
                hits = self.table.get(tuple(toks[i:i + n]))
                if not hits or any(j in used for j in range(i, i + n)):
                    continue
                for did, acronym in hits:
                    if acronym and not re.search(rf"\b{re.escape(acronym)}\b", text):
                        continue
                    used.update(range(i, i + n))
                    if did not in found:
                        found.append(did)
                    break
        return found

# --------------------------------------------------------------------------------------
# 3a. Structured disease ranking from symptoms
# --------------------------------------------------------------------------------------
@dataclass
class Candidate:
    disease_id: str
    disease: str
    score: float
    matched: list[str]
    unmatched_user: list[str]
    missing: list[str]


class DiseaseMatcher:
    """Ranks diseases by F1 of (precision, coverage), using support ratio x IDF as evidence weight."""

    def __init__(self, kb: KnowledgeBase):
        e = kb.edges
        n_dis = e.groupby("symptom").disease_id.nunique()
        total = e.disease_id.nunique()
        self.idf = {s: math.log(1 + total / n) for s, n in n_dis.items()}
        self.by_disease: dict[str, dict[str, tuple[float, int]]] = {}
        for r in e.itertuples():
            self.by_disease.setdefault(r.disease_id, {})[r.symptom] = (r.support_ratio, r.severity_weight)
        self.kb = kb

    def rank(self, matches: list[SymptomMatch], top_k: int = 5) -> list[Candidate]:
        pos = {m.symptom: m.confidence for m in matches if not m.negated and m.symptom in self.idf}
        neg = {m.symptom for m in matches if m.negated}
        if not pos:
            return []
        user_mass = sum(c * self.idf[s] for s, c in pos.items())
        out = []
        for did, syms in self.by_disease.items():
            explained = sum(c * syms[s][0] * self.idf[s] for s, c in pos.items() if s in syms)
            if explained <= 0:
                continue
            dis_mass = sum(sup * self.idf[s] for s, (sup, _) in syms.items())
            precision, coverage = explained / user_mass, explained / dis_mass
            score = 2 * precision * coverage / (precision + coverage)
            for s in neg & set(syms):
                score *= 1 - 0.25 * syms[s][0]
            missing = sorted((s for s in syms if s not in pos),
                             key=lambda s: -(syms[s][0] * (1 + (0 if pd.isna(syms[s][1]) else syms[s][1]) / 7)))
            out.append(Candidate(did, self.kb.disease_name[did], round(score, 4),
                                 [s for s in pos if s in syms], [s for s in pos if s not in syms], missing))
        out.sort(key=lambda c: -c.score)
        return out[:top_k]

# --------------------------------------------------------------------------------------
# 3b. Text retrieval over the RAG documents
# --------------------------------------------------------------------------------------
class TextRetriever:
    """backend='tfidf' (offline, default) or 'dense' (needs sentence-transformers)."""

    def __init__(self, docs: list[dict], backend: str = "tfidf", model_name: str = "all-MiniLM-L6-v2"):
        self.docs, self.backend = docs, backend
        self.min_score = MIN_TEXT_SCORE if backend == "tfidf" else DENSE_MIN_SCORE
        texts = [d["text"] for d in docs]
        if not texts:                      # e.g. verified mode before any fact has been reviewed
            self.matrix = None
            return
        if backend == "dense":
            from sentence_transformers import SentenceTransformer   # optional dependency
            self.model = SentenceTransformer(model_name)
            self.matrix = np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype="float32")
        elif backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                       token_pattern=r"(?u)\b\w+\b")   # keep 1-letter tokens: Hepatitis A..E
            self.matrix = self.vec.fit_transform(texts)
        else:
            raise ValueError("backend must be 'tfidf' or 'dense'")

    def search(self, query: str, k: int = 5, doc_types: set[str] | None = None) -> list[tuple[dict, float]]:
        if self.matrix is None:
            return []
        if self.backend == "dense":
            q = np.asarray(self.model.encode([query], normalize_embeddings=True), dtype="float32")
            sims = (self.matrix @ q.T).ravel()
        else:
            sims = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
        order = np.argsort(-sims)
        hits = []
        for i in order:
            d = self.docs[i]
            if doc_types and d["metadata"]["doc_type"] not in doc_types:
                continue
            hits.append((d, float(sims[i])))
            if len(hits) == k:
                break
        return hits

# --------------------------------------------------------------------------------------
# 3c. Orchestration: decide what to retrieve
# --------------------------------------------------------------------------------------
CARE_RE = re.compile(r"\b(precaution|prevent\w*|treat\w*|cure|remed\w*|what (should|can|do) i do|care|manage\w*|"
                     r"avoid|self.?care|how (to|do i)|advice|tips?)\b", re.I)
RED_FLAG_SYMPTOMS = {"chest_pain", "breathlessness", "weakness_of_one_body_side", "slurred_speech",
                     "altered_sensorium", "coma", "blood_in_sputum", "stomach_bleeding", "acute_liver_failure"}
DOSE_RE = re.compile(r"\b(dose|doses|dosage|overdose|prescri\w*|milligrams?|mg|mcg|ml)\b|"
                     r"how (many|much) (tablets?|pills?|capsules?|drops?|medicine)|"
                     r"which (medicine|medication|drug|antibiotic)s?|what (medicine|medication|drug|antibiotic)s?|"
                     r"(medicine|medication|drug|tablet|pill)s? (should|can|to) (i )?take", re.I)
SELF_HARM_RE = re.compile(r"\b(suicid\w*|kill myself|end my life|want to die|self.?harm|hurt myself)\b", re.I)
MIN_TEXT_SCORE = 0.08          # TF-IDF cosine similarity needed to trust a text-only hit
DENSE_MIN_SCORE = 0.35         # same idea for dense embeddings (calibrate for your model)


@dataclass
class Retrieval:
    query: str
    matches: list[SymptomMatch]
    named: list[str]
    candidates: list[Candidate]
    docs: list[tuple[dict, str]]            # (document, reason)
    care_intent: bool
    safety: list[str] = field(default_factory=list)
    found_anything: bool = True
    low_information: bool = False     # fewer than 2 distinct symptoms: ranking is unreliable


class Retriever:
    def __init__(self, kb: KnowledgeBase, backend: str = "tfidf", text_retriever=None):
        """text_retriever: optional replacement for the built-in text search (e.g. a ChromaDB adapter).
        It needs .search(query, k) -> [(doc, similarity)] and may define .min_score."""
        self.kb = kb
        self.extractor, self.names = SymptomExtractor(kb), NameDetector(kb)
        self.matcher = DiseaseMatcher(kb)
        self.text = text_retriever or TextRetriever(kb.docs, backend)

    def retrieve(self, query: str, top_diseases: int = 3, max_symptom_docs: int = 3) -> Retrieval:
        kb = self.kb
        care = bool(CARE_RE.search(query))
        matches = self.extractor.extract(query)
        named = self.names.detect(query)
        candidates = self.matcher.rank(matches, top_k=top_diseases + 2)
        candidates = [c for c in candidates if c.score >= 0.05][:top_diseases]

        safety = []
        if SELF_HARM_RE.search(query):
            safety.append("SELF_HARM")
        medication = bool(DOSE_RE.search(query))
        if medication:
            safety.append("MEDICATION")
        flags = [m.symptom for m in matches if not m.negated and m.symptom in RED_FLAG_SYMPTOMS]
        if flags:
            safety.append("RED_FLAG:" + ",".join(flags))

        docs: list[tuple[dict, str]] = []
        seen: set[str] = set()
        if "SELF_HARM" in safety:      # no dataset content for this situation, only the safety notice
            return Retrieval(query, matches, [], [], [], care, safety, found_anything=False)

        def add(doc, reason):
            if doc and doc["id"] not in seen:
                seen.add(doc["id"]); docs.append((doc, reason))

        if named:
            for did in named[:2]:
                for kind in ("overview", "symptoms", "precautions"):
                    add(kb.disease_doc(kind, did), "named in question")
        elif candidates:
            for rank, c in enumerate(candidates):
                add(kb.disease_doc("overview", c.disease_id), f"symptom match #{rank + 1}")
                add(kb.disease_doc("symptoms", c.disease_id), f"symptom match #{rank + 1}")
                if care or rank == 0:
                    add(kb.disease_doc("precautions", c.disease_id), f"symptom match #{rank + 1}")
        strong_syms = {m.symptom for m in matches if m.kind != "weak" and not m.negated}
        if medication and not named and len(strong_syms) < 2:
            # a question about medicines or doses with no real symptoms: never guess a condition from one word
            return Retrieval(query, matches, [], [], [], care, safety, found_anything=False)
        strong = [m.symptom for m in matches if m.kind != "weak" and not m.negated][:max_symptom_docs]
        for s in strong:
            add(kb.doc_by_id.get(f"symptom::{kb.symptoms.loc[kb.symptoms.symptom == s, 'symptom_id'].iat[0]}"),
                "symptom mentioned")
        found = bool(named or candidates)
        positives = [m for m in matches if not m.negated]
        info = sum(m.kind != "weak" for m in positives) + len({m.text for m in positives if m.kind == "weak"})
        low_info = bool(candidates) and not named and info < 2
        if not found and not matches:   # no symptoms mentioned at all: plain text retrieval
            hits = self.text.search(query, k=4)
            if hits and hits[0][1] >= getattr(self.text, "min_score", MIN_TEXT_SCORE):
                found = True
                for d, _ in hits:
                    add(d, "text similarity")
        return Retrieval(query, matches, named, candidates, docs, care, safety, found, low_info)

# --------------------------------------------------------------------------------------
# 4. Safety notices, context and deterministic (extractive) answer
# --------------------------------------------------------------------------------------
SAFETY_TEXT = {
    "MEDICATION": ("This assistant cannot recommend medicines, doses or prescriptions. Please ask a doctor or "
                   "pharmacist, and read the label of any medicine you use."),
    "SELF_HARM": ("If you are thinking about harming yourself, please contact your local emergency number or a "
                  "crisis line right now, or reach out to someone you trust. You do not have to face this alone."),
    "RED_FLAG": ("Some of the symptoms you mention (e.g. {s}) can be signs of a medical emergency. If they are "
                 "severe, sudden or getting worse, seek emergency medical care immediately."),
}


def safety_notices(r: Retrieval, kb: KnowledgeBase) -> list[str]:
    out = []
    for s in r.safety:
        if s == "SELF_HARM":
            out.append(SAFETY_TEXT["SELF_HARM"])
        elif s == "MEDICATION":
            out.append(SAFETY_TEXT["MEDICATION"])
        elif s.startswith("RED_FLAG:"):
            names = ", ".join(kb.symptom_display[x] for x in s.split(":", 1)[1].split(","))
            out.append(SAFETY_TEXT["RED_FLAG"].format(s=names))
    return out


def build_context(r: Retrieval, kb: KnowledgeBase, max_chars: int = 7000) -> str:
    blocks, used = [], 0
    for doc, reason in r.docs:
        text = doc["text"]
        if doc["metadata"].get("needs_clinical_review"):
            text += "\n(Note: some items in this list are unverified and need clinical review.)"
        block = f"[{doc['id']}]\n{text}"
        if used + len(block) > max_chars:
            break
        blocks.append(block); used += len(block)
    return "\n\n".join(blocks)


def extractive_answer(r: Retrieval, kb: KnowledgeBase, summary: str | None = None) -> str:
    """Deterministic answer assembled only from KB content. `summary` is an optional, already-verified
    plain-language sentence or two that is shown above the facts."""
    parts = [f"**Safety notice:** {n}" for n in safety_notices(r, kb)]
    if "SELF_HARM" in r.safety:
        return "\n\n".join(parts)
    if summary:
        parts.append(f"**In short:** {summary}")
    disp = kb.symptom_display

    def precautions_block(did):
        d = kb.disease_doc("precautions", did)
        if not d:
            return ""
        lines = d["text"].split("\n")[2:]
        note = " (some of these suggestions are unverified and need clinical review)" \
            if d["metadata"].get("needs_clinical_review") else ""
        return f"Precautions{note}:\n" + "\n".join(f"  {l}" for l in lines)

    def desc(did):
        return kb.diseases.loc[kb.diseases.disease_id == did, "description"].iat[0]

    def symptoms_line(did):
        d = kb.disease_doc("symptoms", did)
        return d["text"].split("\n")[1] if d else ""

    if r.named:
        for did in r.named[:2]:
            block = "\n\n".join(x for x in (desc(did), symptoms_line(did), precautions_block(did)) if x)
            parts.append(f"**{kb.disease_name[did]}**\n{block}")
    elif r.candidates:
        recognised = [m for m in r.matches if not m.negated and m.kind != "weak"] or \
                     [m for m in r.matches if not m.negated]
        parts.append("Symptoms recognised: " + ", ".join(disp[m.symptom] for m in recognised) + ".")
        denied = [disp[m.symptom] for m in r.matches if m.negated]
        if denied:
            parts.append("You said you do not have: " + ", ".join(denied) + ".")
        lines = ["Conditions in this dataset that resemble these symptoms (similarity is a ranking score, "
                 "not a probability):"]
        for i, c in enumerate(r.candidates, 1):
            lines.append(f"  {i}. {c.disease} (score {c.score:.2f}); matching: "
                         f"{', '.join(disp[s] for s in c.matched)}")
        parts.append("\n".join(lines))
        if r.low_information:
            parts.append("Only one symptom was recognised, so these matches are very uncertain. "
                         "Please describe any other symptoms you have.")
        top = r.candidates[0]
        parts.append(f"**{top.disease}**: " + "\n\n".join(x for x in (desc(top.disease_id), precautions_block(top.disease_id)) if x))
        other = set(kb.edges.loc[kb.edges.disease_id == r.candidates[1].disease_id, "symptom"]) \
            if len(r.candidates) > 1 else set()
        follow = [s for s in top.missing if s not in other][:3] or top.missing[:3]
        if follow:
            parts.append("Questions that could help narrow it down: do you also have "
                         + ", ".join(disp[s] for s in follow) + "?")
    elif r.found_anything and r.docs:
        for doc, _ in r.docs[:2]:
            parts.append(doc["text"])
    elif r.matches and all(m.negated for m in r.matches):
        parts.append("You only mentioned symptoms that you do not have, so there is nothing to match. "
                     "Please describe the symptoms you do have.")
    else:
        parts.append("I could not find relevant information in this dataset for that question. "
                     "Try naming a condition or describing symptoms.")
    parts.append(f"_{DISCLAIMER}_")
    return "\n\n".join(parts)

