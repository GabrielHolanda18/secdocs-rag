from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SUPPORTED_VECTOR_BACKENDS = ("local", "chroma")


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path)


def _default_vector_backend() -> str:
    return os.getenv("VECTOR_BACKEND", "local").strip().lower() or "local"


def _default_chroma_persist_dir() -> Path:
    return _resolve_path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma").strip() or "data/chroma")


def _default_chroma_collection() -> str:
    return os.getenv("CHROMA_COLLECTION", "secdocs_chunks").strip() or "secdocs_chunks"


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
    vector_backend: str = field(default_factory=_default_vector_backend)
    chroma_persist_dir: Path = field(default_factory=_default_chroma_persist_dir)
    chroma_collection: str = field(default_factory=_default_chroma_collection)

    def __post_init__(self) -> None:
        normalized = (self.vector_backend or "local").strip().lower()
        object.__setattr__(self, "vector_backend", normalized)
        if normalized not in SUPPORTED_VECTOR_BACKENDS:
            allowed = ", ".join(SUPPORTED_VECTOR_BACKENDS)
            raise ValueError(
                f"VECTOR_BACKEND invalido: '{self.vector_backend}'. Valores aceitos: {allowed}."
            )


def get_settings() -> Settings:
    return Settings()
