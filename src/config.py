from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
VALID_RERANKER_BACKENDS = ("none", "cross_encoder")


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path)


def _parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return float(cleaned)


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip()
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip()
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "tfidf").strip().lower()
    top_k: int = int(os.getenv("TOP_K", "5"))
    min_confidence_score: float = float(os.getenv("MIN_CONFIDENCE_SCORE", "0.20"))
    min_bm25_score: float = float(os.getenv("MIN_BM25_SCORE", "4.0"))
    min_vector_score: float = float(os.getenv("MIN_VECTOR_SCORE", "0.18"))
    dense_cosine_baseline: float = float(os.getenv("DENSE_COSINE_BASELINE", "0.58"))
    max_question_chars: int = int(os.getenv("MAX_QUESTION_CHARS", "500"))
    docs_dir: Path = _resolve_path(os.getenv("DOCS_DIR", "data/docs"))
    uploads_dir: Path = _resolve_path(os.getenv("UPLOADS_DIR", "data/uploads"))
    index_path: Path = _resolve_path(os.getenv("INDEX_PATH", "data/index/secdocs_index.json"))
    audit_log_path: Path = _resolve_path(os.getenv("AUDIT_LOG_PATH", "data/logs/audit.jsonl"))
    request_timeout_s: float = float(os.getenv("REQUEST_TIMEOUT_S", "30.0"))
    reranker_backend: str = field(
        default_factory=lambda: os.getenv("RERANKER_BACKEND", "none").strip().lower() or "none"
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL).strip()
        or DEFAULT_RERANKER_MODEL
    )
    reranker_min_score: float | None = field(
        default_factory=lambda: _parse_optional_float(os.getenv("RERANKER_MIN_SCORE"))
    )

    def __post_init__(self) -> None:
        normalized = (self.reranker_backend or "none").strip().lower()
        if normalized not in VALID_RERANKER_BACKENDS:
            valid = ", ".join(VALID_RERANKER_BACKENDS)
            raise ValueError(
                f"RERANKER_BACKEND invalido: {self.reranker_backend!r}. Use um de: {valid}."
            )
        object.__setattr__(self, "reranker_backend", normalized)


def get_settings() -> Settings:
    return Settings()
