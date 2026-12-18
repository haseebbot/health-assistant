from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_FILE = LOG_DIR / "api_requests.jsonl"

logger = logging.getLogger("health_assistant.api")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)


def log_chat_event(
    *,
    patient_id: str | None,
    session_id: str | None,
    query: str,
    mode: str,
    recommended_specialty: str,
    candidates: list[dict[str, Any]],
    safety_flags: list[str],
    guard_violations: list[str],
    latency_ms: float,
) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "patient_id": patient_id,
        "session_id": session_id,
        "query": query,
        "mode": mode,
        "recommended_specialty": recommended_specialty,
        "top_disease": candidates[0]["disease"] if candidates else None,
        "safety_flags": safety_flags,
        "guard_violations": guard_violations,
        "latency_ms": round(latency_ms, 2),
    }
    with open(AUDIT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(
        "chat mode=%s specialty=%s urgent=%s latency=%.1fms",
        mode,
        recommended_specialty,
        bool(safety_flags),
        latency_ms,
    )
