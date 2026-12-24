from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

# Fallback apenas para desenvolvimento local sem AUDIT_HMAC_KEY: chave aleatoria
# por processo, nunca persistida em disco nem no repositorio.
_EPHEMERAL_AUDIT_KEY = secrets.token_bytes(32)

AUDIT_HMAC_KEY_ENV = "AUDIT_HMAC_KEY"


def _audit_key() -> bytes:
    configured = os.getenv(AUDIT_HMAC_KEY_ENV, "").strip()
    if configured:
        return configured.encode("utf-8")
    return _EPHEMERAL_AUDIT_KEY


def _hmac_hex(value: str) -> str:
    return hmac.new(_audit_key(), value.encode("utf-8"), hashlib.sha256).hexdigest()


def hash_question(question: str) -> str:
    """HMAC-SHA256 completo da pergunta normalizada (minuscula, sem espacos nas pontas)."""
    return _hmac_hex(question.strip().lower())


def hash_filename(filename: str) -> str:
    """HMAC-SHA256 do nome do arquivo para auditoria sem gravar o nome em claro."""
    return _hmac_hex(filename)


def _append_record(log_path: Path, record: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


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
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "ask",
        "question_hash": hash_question(question),
        "decision": decision,
        "rule": rule,
        "confidence": round(confidence, 4),
        "sources": sources,
        "provider_used": provider_used,
        "latency_ms": round(latency_ms, 2),
    }
    _append_record(log_path, record)


def write_upload_event(
    log_path: Path,
    *,
    filename: str,
    accepted: bool,
    reason: str | None = None,
    size_bytes: int | None = None,
    trust_level: str = "user_upload",
) -> None:
    """Registra upload aceito ou rejeitado sem gravar o conteudo nem o nome em claro."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "upload",
        "filename_hash": hash_filename(filename or ""),
        "decision": "accepted" if accepted else "rejected",
        "reason": reason,
        "size_bytes": size_bytes,
        "trust_level": trust_level,
    }
    _append_record(log_path, record)


def write_delete_event(
    log_path: Path,
    *,
    filename: str,
    deleted: bool,
    reason: str | None = None,
    trust_level: str = "user_upload",
) -> None:
    """Registra remocao de upload sem gravar o nome em claro."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "delete",
        "filename_hash": hash_filename(filename or ""),
        "decision": "deleted" if deleted else "rejected",
        "reason": reason,
        "trust_level": trust_level,
    }
    _append_record(log_path, record)


def write_reindex_event(
    log_path: Path,
    *,
    success: bool,
    doc_count: int = 0,
    chunk_count: int = 0,
    skipped_count: int = 0,
    reason: str | None = None,
) -> None:
    """Registra o resultado de uma reindexacao (manual, upload ou API)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "reindex",
        "decision": "succeeded" if success else "failed",
        "doc_count": doc_count,
        "chunk_count": chunk_count,
        "skipped_count": skipped_count,
        "reason": reason,
    }
    _append_record(log_path, record)
