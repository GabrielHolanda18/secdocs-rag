from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.audit import write_reindex_event
from src.config import get_settings
from src.ingest import build_index
from src.pipeline import SecDocsRAG

app = FastAPI(
    title="SecDocs RAG API",
    description="Assistente auditavel de politicas e playbooks de seguranca com busca hibrida e guardrails.",
    version="0.1.0",
)

rag = SecDocsRAG(settings=get_settings())


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Pergunta sobre politicas de seguranca.")
    top_k: int | None = Field(default=None, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    cfg = get_settings()
    return {
        "status": "ok",
        "llm_provider": cfg.llm_provider,
        "embedding_provider": cfg.embedding_provider,
        "min_confidence_score": cfg.min_confidence_score,
        "indexed_chunks": rag.retriever.index["chunk_count"] if rag.retriever.index else 0,
    }


@app.post("/ingest")
def ingest() -> dict:
    cfg = get_settings()
    try:
        stats = build_index(cfg)
    except Exception as exc:
        write_reindex_event(
            cfg.audit_log_path,
            success=False,
            reason=f"{type(exc).__name__}: {exc}",
        )
        raise
    write_reindex_event(
        cfg.audit_log_path,
        success=True,
        doc_count=stats["doc_count"],
        chunk_count=stats["chunk_count"],
        skipped_count=len(stats.get("skipped_files", [])),
    )
    rag.reload_index()
    return {
        "status": "indexed",
        "embedding_provider": stats["embedding_provider"],
        "doc_count": stats["doc_count"],
        "chunk_count": stats["chunk_count"],
        "official_doc_count": stats["official_doc_count"],
        "user_upload_doc_count": stats["user_upload_doc_count"],
        "skipped_files": stats.get("skipped_files", []),
    }


@app.post("/ask")
def ask(payload: AskRequest) -> dict:
    result = rag.ask(payload.question, top_k=payload.top_k)
    return result.to_dict()
