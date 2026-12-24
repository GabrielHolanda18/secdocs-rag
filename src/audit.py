from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def hash_question(question: str) -> str:
    return hashlib.sha256(question.strip().lower().encode("utf-8")).hexdigest()[:16]


def write_audit_event(
    log_path: Path,
    *,
    question: str,
    decision: str,
    rule: str | None,
    confidence: float,
    sources: list[str],
    provider_used: str,
    latency_ms: float,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question_hash": hash_question(question),
        "decision": decision,
        "rule": rule,
        "confidence": round(confidence, 4),
        "sources": sources,
        "provider_used": provider_used,
        "latency_ms": round(latency_ms, 2),
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
