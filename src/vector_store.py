from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import Settings

CITATION_METADATA_FIELDS = (
    "chunk_id",
    "doc_id",
    "source",
    "title",
    "section",
    "trust_level",
)


class ChromaDependencyError(ImportError):
    """Erro claro quando VECTOR_BACKEND=chroma e usado sem chromadb instalado."""


@dataclass(frozen=True)
class VectorSearchResult:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str
    text: str
    trust_level: str
    score: float


def _import_chromadb() -> Any:
    try:
        return importlib.import_module("chromadb")
    except ImportError as exc:
        raise ChromaDependencyError(
            "VECTOR_BACKEND=chroma requer a dependencia opcional 'chromadb'. "
            "Instale com 'pip install chromadb' ou use VECTOR_BACKEND=local."
        ) from exc


_DIMENSION_MISMATCH_RE = re.compile(
    r"expecting embedding with dimension of \d+, got \d+",
    re.IGNORECASE,
)


def _is_embedding_dimension_mismatch(exc: Exception) -> bool:
    """Identifica erro de dimensao de embedding no Chroma sem importacao ansiosa."""
    if type(exc).__name__ not in {"InvalidArgumentError", "InvalidDimensionException", "ValueError"}:
        return False
    msg = str(exc)
    return bool(_DIMENSION_MISMATCH_RE.search(msg)) or "embedding dimension" in msg.lower()


def _distance_to_similarity(distance: float | None) -> float:
    if distance is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - float(distance)))


class ChromaVectorStore:
    """Adaptador leve com importacao preguicosa para persistencia vetorial no ChromaDB."""

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str = "secdocs_chunks",
        *,
        client: Any | None = None,
        collection: Any | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._client = client
        self._collection = collection
        self._has_injected_collection = collection is not None

    @classmethod
    def from_settings(cls, settings: Settings) -> ChromaVectorStore:
        return cls(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection,
        )

    def _get_client(self) -> Any:
        if self._client is None:
            chromadb = _import_chromadb()
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            client_kwargs: dict[str, Any] = {"path": str(self.persist_dir)}
            settings_cls = getattr(getattr(chromadb, "config", None), "Settings", None)
            if settings_cls is not None:
                client_kwargs["settings"] = settings_cls(anonymized_telemetry=False)
            self._client = chromadb.PersistentClient(**client_kwargs)
        return self._client

    def _get_collection(self) -> Any:
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def ensure_ready(self) -> Any:
        """Valida dependencia e inicializa a colecao sob demanda."""
        return self._get_collection()

    def refresh(self) -> None:
        """Descarta handle em cache quando gerenciado por cliente para refletir reindexacoes."""
        if self._client is not None or not self._has_injected_collection:
            self._collection = None

    def count(self) -> int:
        collection = self._get_collection()
        if hasattr(collection, "count"):
            return int(collection.count())
        existing = collection.get(include=[])
        return len(existing.get("ids") or [])

    def delete_stale_ids(self, keep_ids: set[str]) -> int:
        collection = self._get_collection()
        if not hasattr(collection, "get") or not hasattr(collection, "delete"):
            return 0
        existing = collection.get(include=[])
        stale = [cid for cid in (existing.get("ids") or []) if cid not in keep_ids]
        if stale:
            collection.delete(ids=stale)
        return len(stale)

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> int:
        if not chunks:
            return 0

        collection = self._get_collection()
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str]] = []
        embeddings: list[list[float]] = []
        has_all_dense = True

        for chunk in chunks:
            chunk_id = str(chunk["chunk_id"])
            source = str(chunk["source"])
            ids.append(chunk_id)
            documents.append(str(chunk["text"]))
            metadatas.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": str(chunk.get("doc_id", source)),
                    "source": source,
                    "title": str(chunk["title"]),
                    "section": str(chunk["section"]),
                    "trust_level": str(chunk.get("trust_level", "unknown")),
                }
            )
            dense_vec = chunk.get("dense_embedding")
            if isinstance(dense_vec, list) and dense_vec:
                embeddings.append([float(v) for v in dense_vec])
            else:
                has_all_dense = False

        kwargs: dict[str, Any] = {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
        }
        if has_all_dense and len(embeddings) == len(chunks):
            dims = {len(vec) for vec in embeddings}
            if len(dims) > 1:
                raise ValueError(
                    f"Lote de chunks contem dimensoes de embedding inconsistentes: {sorted(dims)}."
                )
            kwargs["embeddings"] = embeddings

        try:
            collection.upsert(**kwargs)
        except Exception as exc:
            if not _is_embedding_dimension_mismatch(exc):
                raise
            self.reset()
            collection = self._get_collection()
            collection.upsert(**kwargs)
        return len(ids)

    def search(
        self,
        query_text: str | None = None,
        *,
        query_embedding: list[float] | None = None,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        if top_k <= 0:
            return []
        if query_embedding is None and (not query_text or not query_text.strip()):
            return []

        collection = self._get_collection()
        n_results = top_k
        if hasattr(collection, "count"):
            total = int(collection.count())
            if total == 0:
                return []
            n_results = min(top_k, total)

        query_kwargs: dict[str, Any] = {
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if query_embedding is not None:
            query_kwargs["query_embeddings"] = [[float(v) for v in query_embedding]]
        else:
            query_kwargs["query_texts"] = [query_text]
        if where:
            query_kwargs["where"] = where

        raw = collection.query(**query_kwargs)
        raw_ids = raw.get("ids") or [[]]
        ids = raw_ids[0] if raw_ids else []
        if not ids:
            return []

        raw_docs = raw.get("documents") or [[]]
        docs = raw_docs[0] if raw_docs else []
        raw_metas = raw.get("metadatas") or [[]]
        metas = raw_metas[0] if raw_metas else []
        raw_dists = raw.get("distances") or [[]]
        dists = raw_dists[0] if raw_dists else []

        results: list[VectorSearchResult] = []
        for idx, cid in enumerate(ids):
            meta = (metas[idx] if idx < len(metas) else None) or {}
            doc = docs[idx] if idx < len(docs) else ""
            dist = dists[idx] if idx < len(dists) else None
            source = str(meta.get("source", ""))
            results.append(
                VectorSearchResult(
                    chunk_id=str(meta.get("chunk_id") or cid),
                    doc_id=str(meta.get("doc_id") or source),
                    source=source,
                    title=str(meta.get("title", "")),
                    section=str(meta.get("section", "")),
                    text=str(doc if doc is not None else ""),
                    trust_level=str(meta.get("trust_level", "unknown")),
                    score=_distance_to_similarity(dist),
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results

    def reset(self) -> None:
        if self._client is not None:
            self._delete_collection_if_exists(self._client)
            self._collection = None
            self._get_collection()
            return

        if self._collection is not None:
            if hasattr(self._collection, "reset"):
                self._collection.reset()
                return
            existing = self._collection.get(include=[])
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
            return

        client = self._get_client()
        self._delete_collection_if_exists(client)
        self._collection = None
        self._get_collection()

    def _delete_collection_if_exists(self, client: Any) -> None:
        try:
            client.delete_collection(name=self.collection_name)
        except Exception as exc:
            if (
                type(exc).__name__ not in {"NotFoundError", "ValueError"}
                and "does not exist" not in str(exc).lower()
            ):
                raise
