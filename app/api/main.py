from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.core.logging import log_chat_event
from app.rag.chroma_adapter import ChromaTextRetriever
from app.rag.core import DEFAULT_DATA, DISCLAIMER
from app.rag.llm_backends import make_backend
from app.rag.pipeline import RAGPipeline, source_label
from app.rag.retriever import Retriever as ChromaRetriever

load_dotenv()

DISEASE_SPECIALTIES: dict[str, str] = {
    "acne": "Dermatologist",
    "fungal infection": "Dermatologist",
    "impetigo": "Dermatologist",
    "psoriasis": "Dermatologist",
    "drug reaction": "Dermatologist / Allergist",
    "allergy": "Allergist / Immunologist",
    "aids": "Infectious Disease Specialist",
    "chickenpox": "Infectious Disease Specialist",
    "dengue": "Infectious Disease Specialist",
    "malaria": "Infectious Disease Specialist",
    "typhoid": "Infectious Disease Specialist",
    "tuberculosis": "Pulmonologist / Infectious Disease Specialist",
    "hepatitis a": "Hepatologist / Gastroenterologist",
    "hepatitis b": "Hepatologist / Gastroenterologist",
    "hepatitis c": "Hepatologist / Gastroenterologist",
    "hepatitis d": "Hepatologist / Gastroenterologist",
    "hepatitis e": "Hepatologist / Gastroenterologist",
    "alcoholic hepatitis": "Hepatologist / Gastroenterologist",
    "chronic cholestasis": "Hepatologist / Gastroenterologist",
    "jaundice": "Hepatologist / Gastroenterologist",
    "gerd": "Gastroenterologist",
    "gastroenteritis": "Gastroenterologist",
    "peptic ulcer disease": "Gastroenterologist",
    "dimorphic hemorrhoids (piles)": "Gastroenterologist / Proctologist",
    "bronchial asthma": "Pulmonologist",
    "pneumonia": "Pulmonologist",
    "common cold": "General Physician",
    "hypertension": "Cardiologist",
    "heart attack": "Cardiologist",
    "varicose veins": "Vascular Surgeon",
    "diabetes": "Endocrinologist",
    "hyperthyroidism": "Endocrinologist",
    "hypothyroidism": "Endocrinologist",
    "hypoglycemia": "Endocrinologist",
    "migraine": "Neurologist",
    "paralysis (brain hemorrhage)": "Neurologist",
    "benign paroxysmal positional vertigo (bppv)": "ENT Specialist / Neurologist",
    "arthritis": "Rheumatologist / Orthopedist",
    "osteoarthritis": "Orthopedist / Rheumatologist",
    "cervical spondylosis": "Orthopedist / Neurologist",
    "urinary tract infection": "Urologist",
}


def get_specialty(disease_name: str) -> str:
    return DISEASE_SPECIALTIES.get(disease_name.strip().lower(), "General Physician")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="Patient symptom description or question")
    patient_id: str | None = Field(default=None, description="Optional patient correlation ID")
    session_id: str | None = Field(default=None, description="Optional chat session ID")


class SymptomMatch(BaseModel):
    name: str
    match_type: str
    negated: bool


class DiseaseCandidate(BaseModel):
    disease: str
    confidence_score: float
    recommended_specialty: str


class ChatResponse(BaseModel):
    answer: str
    disclaimer: str
    mode: str
    candidates: list[DiseaseCandidate]
    recommended_specialty: str
    recognized_symptoms: list[SymptomMatch]
    safety_flags: list[str]
    sources: list[str]
    requires_urgent_care: bool


def _strip_footer(text: str) -> str:
    skip_prefixes = (
        "_This information comes from a small educational dataset.",
        "_Dataset status:",
        "_Uses only clinician-verified facts",
        "Sources:",
    )
    blocks = [b for b in text.split("\n\n") if not b.strip().startswith(skip_prefixes)]
    return "\n\n".join(blocks).strip()


state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    data_dir = os.getenv("ASSISTANT_DATA_DIR", str(DEFAULT_DATA))
    kb_mode = os.getenv("KB_MODE", "all")
    llm_backend_name = os.getenv("LLM_BACKEND", "ollama")
    llm_model = os.getenv("LLM_MODEL", "qwen2.5:3b")
    llm_base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    strict_quotes = os.getenv("STRICT_QUOTES", "false").lower() == "true"
    style = os.getenv("RAG_STYLE", "hybrid")

    inner_chroma = ChromaRetriever()
    retriever_factory = lambda kb: ChromaTextRetriever(
        kb, inner_chroma, metric="l2", min_score=0.35
    )

    backend = None if llm_backend_name == "none" else make_backend(
        llm_backend_name, llm_model, llm_base_url
    )

    state["pipeline"] = RAGPipeline(
        data_dir,
        mode=kb_mode,
        backend=backend,
        style=style,
        strict_quotes=strict_quotes,
        text_retriever=retriever_factory,
    )
    yield
    state.clear()


app = FastAPI(
    title="Health Assistant RAG Service",
    description="Standalone educational symptom & disease knowledge service with specialist referral mapping.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check():
    pipe: RAGPipeline | None = state.get("pipeline")
    return {
        "status": "ok" if pipe is not None else "initializing",
        "kb_mode": pipe.kb.mode if pipe else None,
        "data_version": pipe.version if pipe else None,
    }


@app.get("/api/v1/diseases")
def list_diseases():
    pipe: RAGPipeline | None = state.get("pipeline")
    if pipe is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized yet.")
    items = [
        {
            "disease_id": did,
            "disease": name,
            "recommended_specialty": get_specialty(name),
        }
        for did, name in sorted(pipe.kb.disease_name.items())
    ]
    return {"count": len(items), "diseases": items}


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    pipe: RAGPipeline | None = state.get("pipeline")
    if pipe is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized yet.")

    t0 = time.perf_counter()
    clean_query = req.message.strip()
    result = pipe.ask(clean_query)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    clean_text = _strip_footer(result["answer"])
    human_sources = list(
        dict.fromkeys(source_label(src_id, pipe.kb) for src_id in result.get("sources", []))
    )
    safety = result.get("safety", [])

    candidates = [
        DiseaseCandidate(
            disease=name,
            confidence_score=round(float(score), 4),
            recommended_specialty=get_specialty(name),
        )
        for name, score in result.get("candidates", [])
    ]
    top_specialty = candidates[0].recommended_specialty if candidates else "General Physician"

    log_chat_event(
        patient_id=req.patient_id,
        session_id=req.session_id,
        query=clean_query,
        mode=result["mode"],
        recommended_specialty=top_specialty,
        candidates=[c.model_dump() for c in candidates],
        safety_flags=safety,
        guard_violations=result.get("guard_violations", []),
        latency_ms=latency_ms,
    )

    return ChatResponse(
        answer=clean_text,
        disclaimer=DISCLAIMER,
        mode=result["mode"],
        candidates=candidates,
        recommended_specialty=top_specialty,
        recognized_symptoms=[
            SymptomMatch(name=sym, match_type=kind, negated=neg)
            for sym, kind, neg in result.get("symptoms", [])
        ],
        safety_flags=safety,
        sources=human_sources,
        requires_urgent_care=bool(safety),
    )
