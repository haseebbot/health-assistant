# Health Assistant (standalone RAG service)

Educational project. Not medical advice. Built as a separate service; the existing UI integrates with it last.

## Layout
| Path | Purpose |
|---|---|
| `app/rag/` | retrieval, answer guard, LLM backends, pipeline |
| `app/kb/` | knowledge-base tools: build documents, clinician review, audit |
| `app/api/` | HTTP API (the only surface the UI will talk to) |
| `app/core/` | config and logging |
| `data/raw/` | the 6 original CSVs. Never edited |
| `data/processed/` | cleaned tables, review status, RAG documents |
| `data/review/` | review sheets for clinicians |
| `data/index/` | generated indexes (git-ignored) |
| `scripts/` | one-off scripts (preflight, data cleaning) |
| `tests/` | automated tests |
| `models/` | local model files (git-ignored) |
| `logs/` | logs and the preflight report (git-ignored) |
| `docs/`, `deploy/` | notes; service files and Docker later |

## Build order
1. Skeleton and VM preflight  <- you are here
2. Python environment and dependencies
3. Data: place raw CSVs, run cleaning, audit
4. Port the RAG core into `app/`
5. Local LLM runtime and model
6. HTTP API
7. Tests, logging, hardening
8. Integrate with the UI
