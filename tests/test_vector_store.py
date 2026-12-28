from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.config import get_settings
from src.ingest import build_index, save_uploaded_document
from src.retriever import HybridRetriever
from src.text_utils import dense_cosine, tokenize
from src.vector_store import ChromaDependencyError, ChromaVectorStore


class _FakeChromaCollection:
    """Colecao Chroma em memoria para testes sem rede nem dependencia externa."""

    def __init__(self, name: str, metadata: dict[str, Any] | None = None) -> None:
        self.name = name
        self.metadata = dict(metadata or {})
        self._items: dict[str, dict[str, Any]] = {}
        self.upsert_calls = 0
        self.query_calls = 0

    def count(self) -> int:
        return len(self._items)

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]] | None = None,
    ) -> None:
        self.upsert_calls += 1
        for idx, cid in enumerate(ids):
            self._items[cid] = {
                "id": cid,
                "document": documents[idx],
                "metadata": dict(metadatas[idx]),
                "embedding": list(embeddings[idx]) if embeddings is not None else None,
            }

    def get(self, *, include: list[str] | None = None) -> dict[str, Any]:
        return {"ids": list(self._items.keys())}

    def delete(self, *, ids: list[str]) -> None:
        for cid in ids:
            self._items.pop(cid, None)

    def query(
        self,
        *,
        query_texts: list[str] | None = None,
        query_embeddings: list[list[float]] | None = None,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        self.query_calls += 1
        candidates = list(self._items.values())
        if where:
            candidates = [
                item
                for item in candidates
                if all(item["metadata"].get(k) == v for k, v in where.items())
            ]

        scored: list[tuple[float, dict[str, Any]]] = []
        if query_embeddings is not None:
            q_vec = query_embeddings[0]
            for item in candidates:
                emb = item.get("embedding") or []
                sim = dense_cosine(q_vec, emb) if emb else 0.0
                scored.append((max(0.0, 1.0 - sim), item))
        else:
            q_tokens = set(tokenize((query_texts or [""])[0]))
            for item in candidates:
                meta = item["metadata"]
                doc_tokens = set(
                    tokenize(f"{meta.get('title', '')} {meta.get('section', '')} {item['document']}")
                )
                overlap = (len(q_tokens & doc_tokens) / len(q_tokens)) if q_tokens else 0.0
                scored.append((max(0.0, 1.0 - overlap), item))

        scored.sort(key=lambda pair: pair[0])
        top = scored[:n_results]
        return {
            "ids": [[item["id"] for _, item in top]],
            "documents": [[item["document"] for _, item in top]],
            "metadatas": [[dict(item["metadata"]) for _, item in top]],
            "distances": [[dist for dist, _ in top]],
        }


class _FakeChromaClient:
    def __init__(self, path: str) -> None:
        self.path = path
        self.collections: dict[str, _FakeChromaCollection] = {}
        self.deleted_collections: list[str] = []

    def get_or_create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> _FakeChromaCollection:
        if name not in self.collections:
            self.collections[name] = _FakeChromaCollection(name=name, metadata=metadata)
        return self.collections[name]

    def delete_collection(self, name: str) -> None:
        if name not in self.collections:
            raise ValueError(f"Collection {name} does not exist.")
        del self.collections[name]
        self.deleted_collections.append(name)


def _sample_chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "01_politica_senhas_mfa.md#c1",
            "doc_id": "SEC-POL-01",
            "source": "01_politica_senhas_mfa.md",
            "title": "Politica de Senhas e MFA",
            "section": "Contas Administrativas",
            "text": "Contas administrativas exigem senha minima de 16 caracteres e MFA obrigatorio.",
            "trust_level": "official",
        },
        {
            "chunk_id": "nota_usuario.txt#c1",
            "doc_id": "nota_usuario.txt",
            "source": "nota_usuario.txt",
            "title": "Nota Usuario",
            "section": "Conteudo",
            "text": "Anotacao enviada pelo usuario sobre backups mensais de laboratorio.",
            "trust_level": "user_upload",
        },
    ]


def test_config_vector_backend_defaults_and_validation(monkeypatch) -> None:
    monkeypatch.delenv("VECTOR_BACKEND", raising=False)
    monkeypatch.delenv("CHROMA_PERSIST_DIR", raising=False)
    monkeypatch.delenv("CHROMA_COLLECTION", raising=False)

    cfg = get_settings()
    assert cfg.vector_backend == "local"
    assert cfg.chroma_persist_dir.parts[-2:] == ("data", "chroma")
    assert cfg.chroma_collection == "secdocs_chunks"

    monkeypatch.setenv("VECTOR_BACKEND", "CHROMA")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", "data/custom_chroma")
    monkeypatch.setenv("CHROMA_COLLECTION", "minha_colecao")
    cfg_chroma = get_settings()
    assert cfg_chroma.vector_backend == "chroma"
    assert cfg_chroma.chroma_persist_dir.parts[-2:] == ("data", "custom_chroma")
    assert cfg_chroma.chroma_collection == "minha_colecao"

    with pytest.raises(ValueError, match="VECTOR_BACKEND invalido"):
        replace(cfg, vector_backend="qdrant")


def test_chroma_store_upsert_search_and_reset_with_fake_collection(tmp_path: Path) -> None:
    fake_col = _FakeChromaCollection("secdocs_chunks")
    store = ChromaVectorStore(tmp_path / "chroma", "secdocs_chunks", collection=fake_col)

    chunks = _sample_chunks()
    assert store.upsert_chunks(chunks) == 2
    assert fake_col.count() == 2

    # Upsert no mesmo chunk_id atualiza sem duplicar.
    updated = [dict(chunks[0], text="Contas administrativas exigem senha de 16 caracteres com MFA.")]
    assert store.upsert_chunks(updated) == 1
    assert fake_col.count() == 2

    hits = store.search("senha minima contas administrativas", top_k=2)
    assert hits
    top = hits[0]
    assert top.chunk_id == "01_politica_senhas_mfa.md#c1"
    assert top.doc_id == "SEC-POL-01"
    assert top.source == "01_politica_senhas_mfa.md"
    assert top.title == "Politica de Senhas e MFA"
    assert top.section == "Contas Administrativas"
    assert top.text == "Contas administrativas exigem senha de 16 caracteres com MFA."
    assert top.trust_level == "official"
    assert top.score > 0.0

    store.reset()
    assert fake_col.count() == 0
    assert store.search("senha minima", top_k=2) == []


def test_chroma_store_preserves_trust_level_and_supports_where_filter(tmp_path: Path) -> None:
    fake_col = _FakeChromaCollection("secdocs_chunks")
    store = ChromaVectorStore(tmp_path / "chroma", "secdocs_chunks", collection=fake_col)
    store.upsert_chunks(_sample_chunks())

    all_hits = store.search("backups laboratorio usuario", top_k=5)
    trust_by_id = {hit.chunk_id: hit.trust_level for hit in all_hits}
    assert trust_by_id == {
        "01_politica_senhas_mfa.md#c1": "official",
        "nota_usuario.txt#c1": "user_upload",
    }

    upload_only = store.search(
        "backups laboratorio",
        top_k=5,
        where={"trust_level": "user_upload"},
    )
    assert len(upload_only) == 1
    assert upload_only[0].source == "nota_usuario.txt"
    assert upload_only[0].trust_level == "user_upload"
    assert upload_only[0].section == "Conteudo"
    assert upload_only[0].title == "Nota Usuario"


def test_chroma_store_upsert_and_search_with_dense_embeddings(tmp_path: Path) -> None:
    fake_col = _FakeChromaCollection("secdocs_chunks")
    store = ChromaVectorStore(tmp_path / "chroma", "secdocs_chunks", collection=fake_col)

    chunks = _sample_chunks()
    chunks[0]["dense_embedding"] = [1.0, 0.0]
    chunks[1]["dense_embedding"] = [0.0, 1.0]
    store.upsert_chunks(chunks)

    hits = store.search(query_embedding=[0.95, 0.05], top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk_id == "01_politica_senhas_mfa.md#c1"
    assert hits[0].score > hits[1].score


def test_chroma_store_reset_with_fake_client_recreates_collection(tmp_path: Path) -> None:
    fake_client = _FakeChromaClient(str(tmp_path / "chroma"))
    store = ChromaVectorStore(tmp_path / "chroma", "secdocs_chunks", client=fake_client)

    # Reset antes da primeira criacao nao falha.
    store.reset()
    assert store.upsert_chunks(_sample_chunks()) == 2
    assert fake_client.collections["secdocs_chunks"].count() == 2

    store.reset()
    assert "secdocs_chunks" in fake_client.deleted_collections
    assert fake_client.collections["secdocs_chunks"].count() == 0


def test_missing_chromadb_raises_clear_error(tmp_path: Path, monkeypatch) -> None:
    real_import = importlib.import_module

    def _fail_chromadb(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "chromadb":
            raise ModuleNotFoundError("No module named 'chromadb'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fail_chromadb)

    # Instanciacao e preguicosa e nao deve importar chromadb.
    store = ChromaVectorStore(tmp_path / "chroma", "secdocs_chunks")

    with pytest.raises(ChromaDependencyError, match=r"VECTOR_BACKEND=chroma.*chromadb.*VECTOR_BACKEND=local"):
        store.upsert_chunks(_sample_chunks())

    with pytest.raises(ChromaDependencyError, match="pip install chromadb"):
        store.search("senha")

    with pytest.raises(ChromaDependencyError, match="chromadb"):
        store.reset()

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "politica.md").write_text(
        "# Politica\n\nContas administrativas exigem senha minima de 16 caracteres.",
        encoding="utf-8",
    )
    cfg = replace(
        get_settings(),
        docs_dir=docs_dir,
        uploads_dir=tmp_path / "uploads",
        index_path=tmp_path / "index" / "idx.json",
        chroma_persist_dir=tmp_path / "chroma",
        vector_backend="chroma",
        embedding_provider="tfidf",
    )
    with pytest.raises(ChromaDependencyError, match="chromadb"):
        build_index(cfg)


def test_local_default_backend_does_not_import_or_use_chroma(tmp_path: Path, monkeypatch) -> None:
    real_import = importlib.import_module

    def _forbid_chromadb(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "chromadb":
            raise AssertionError("chromadb nao deveria ser importado com VECTOR_BACKEND=local")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _forbid_chromadb)

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "01_politica_senhas_mfa.md").write_text(
        "# Politica de Senhas e MFA\n\n"
        "## Contas Administrativas\n\n"
        "Contas administrativas exigem senha minima de 16 caracteres e MFA obrigatorio.",
        encoding="utf-8",
    )
    cfg = replace(
        get_settings(),
        docs_dir=docs_dir,
        uploads_dir=tmp_path / "uploads",
        index_path=tmp_path / "index" / "idx.json",
        vector_backend="local",
        embedding_provider="tfidf",
    )

    stats = build_index(cfg)
    assert stats["vector_backend"] == "local"
    assert stats["chunk_count"] == 1

    retriever = HybridRetriever(cfg)
    assert retriever.vector_store is None
    results = retriever.search("Qual o tamanho minimo de senha administrativa?")
    assert results
    assert results[0].source == "01_politica_senhas_mfa.md"
    assert results[0].trust_level == "official"


def test_ingest_and_retriever_integrate_with_chroma_backend(tmp_path: Path, monkeypatch) -> None:
    import src.vector_store as vs_mod

    shared_clients: dict[str, _FakeChromaClient] = {}

    class _FakeChromaModule:
        @staticmethod
        def PersistentClient(path: str) -> _FakeChromaClient:
            if path not in shared_clients:
                shared_clients[path] = _FakeChromaClient(path)
            return shared_clients[path]

    monkeypatch.setattr(vs_mod, "_import_chromadb", lambda: _FakeChromaModule)

    docs_dir = tmp_path / "docs"
    uploads_dir = tmp_path / "uploads"
    docs_dir.mkdir()
    (docs_dir / "01_politica_senhas_mfa.md").write_text(
        "# Politica de Senhas e MFA\n\n"
        "## Contas Administrativas\n\n"
        "Contas administrativas exigem senha minima de 16 caracteres e MFA obrigatorio.",
        encoding="utf-8",
    )
    save_uploaded_document(
        uploads_dir,
        "guia_upload.txt",
        b"Guia enviado por usuario explicando configuracao de VPN corporativa e rotacao de chaves.",
    )

    chroma_dir = tmp_path / "chroma"
    cfg = replace(
        get_settings(),
        docs_dir=docs_dir,
        uploads_dir=uploads_dir,
        index_path=tmp_path / "index" / "idx.json",
        chroma_persist_dir=chroma_dir,
        chroma_collection="secdocs_test",
        vector_backend="chroma",
        embedding_provider="tfidf",
    )

    stats = build_index(cfg)
    assert stats["vector_backend"] == "chroma"
    assert stats["doc_count"] == 2
    assert stats["chunk_count"] == 2

    client = shared_clients[str(chroma_dir)]
    collection = client.collections["secdocs_test"]
    assert collection.count() == 2
    assert collection.metadata == {"hnsw:space": "cosine"}

    retriever = HybridRetriever(cfg)
    assert retriever.vector_store is not None

    official_hits = retriever.search("senha minima contas administrativas", top_k=2)
    assert official_hits
    assert official_hits[0].source == "01_politica_senhas_mfa.md"
    assert official_hits[0].title == "Politica de Senhas e MFA"
    assert official_hits[0].section == "Contas Administrativas"
    assert official_hits[0].trust_level == "official"
    assert official_hits[0].vector_score > 0.0
    assert collection.query_calls >= 1

    upload_hits = retriever.search("VPN corporativa rotacao chaves", top_k=2)
    assert upload_hits
    assert upload_hits[0].source == "guia_upload.txt"
    assert upload_hits[0].trust_level == "user_upload"

    # Reindexacao + reload descarta handle antigo e continua usando a nova colecao.
    build_index(cfg)
    retriever.reload()
    refreshed_hits = retriever.search("senha minima contas administrativas", top_k=2)
    assert refreshed_hits
    assert refreshed_hits[0].source == "01_politica_senhas_mfa.md"
    assert client.collections["secdocs_test"].query_calls >= 1


def test_chroma_upsert_dimension_mismatch_resets_and_retries(tmp_path: Path) -> None:
    class InvalidArgumentError(Exception):
        pass

    class _DimCheckedCollection(_FakeChromaCollection):
        def __init__(self, name: str, metadata: dict[str, Any] | None = None) -> None:
            super().__init__(name, metadata)
            self._dim: int | None = None

        def upsert(
            self,
            *,
            ids: list[str],
            documents: list[str],
            metadatas: list[dict[str, Any]],
            embeddings: list[list[float]] | None = None,
        ) -> None:
            if embeddings is not None and embeddings:
                new_dim = len(embeddings[0])
                if self._dim is not None and new_dim != self._dim:
                    raise InvalidArgumentError(
                        f"Collection expecting embedding with dimension of {self._dim}, got {new_dim}"
                    )
                self._dim = new_dim
            super().upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )

    class _DimCheckedClient(_FakeChromaClient):
        def get_or_create_collection(
            self,
            *,
            name: str,
            metadata: dict[str, Any] | None = None,
        ) -> _DimCheckedCollection:
            if name not in self.collections:
                self.collections[name] = _DimCheckedCollection(name, metadata)
            return self.collections[name]  # type: ignore[return-value]

    def _chunk(cid: str, dim: int, val: float) -> dict[str, Any]:
        return {
            "chunk_id": cid,
            "doc_id": "doc.md",
            "source": "doc.md",
            "title": "Doc",
            "section": "Sec",
            "text": "Texto de teste",
            "trust_level": "official",
            "dense_embedding": [val] * dim,
        }

    client = _DimCheckedClient(str(tmp_path / "chroma"))
    store = ChromaVectorStore(tmp_path / "chroma", collection_name="dim_test", client=client)

    assert store.upsert_chunks([_chunk("old_384", 384, 0.1)]) == 1
    assert store.count() == 1

    # 384 -> 768 deve resetar a colecao e concluir o upsert com os novos vetores.
    assert store.upsert_chunks([_chunk("new_768", 768, 0.2)]) == 1
    assert client.deleted_collections == ["dim_test"]
    assert store.count() == 1
    assert list(client.collections["dim_test"]._items.keys()) == ["new_768"]

    # 768 -> 384 tambem deve resetar e concluir o upsert.
    assert store.upsert_chunks([_chunk("back_384", 384, 0.3)]) == 1
    assert client.deleted_collections == ["dim_test", "dim_test"]
    assert list(client.collections["dim_test"]._items.keys()) == ["back_384"]


def test_chroma_upsert_non_dimension_and_mixed_batch_errors_do_not_reset(tmp_path: Path) -> None:
    class InvalidArgumentError(Exception):
        pass

    error_to_raise: Exception | None = None

    class _FailingCollection(_FakeChromaCollection):
        def upsert(self, **kwargs: Any) -> None:
            if error_to_raise is not None:
                raise error_to_raise
            super().upsert(**kwargs)

    class _TrackingClient(_FakeChromaClient):
        def get_or_create_collection(
            self,
            *,
            name: str,
            metadata: dict[str, Any] | None = None,
        ) -> _FailingCollection:
            if name not in self.collections:
                self.collections[name] = _FailingCollection(name, metadata)
            return self.collections[name]  # type: ignore[return-value]

    def _chunk(cid: str, dim: int) -> dict[str, Any]:
        return {
            "chunk_id": cid,
            "doc_id": "doc.md",
            "source": "doc.md",
            "title": "Doc",
            "section": "Sec",
            "text": "Texto de teste",
            "trust_level": "official",
            "dense_embedding": [0.1] * dim,
        }

    client = _TrackingClient(str(tmp_path / "chroma"))
    store = ChromaVectorStore(tmp_path / "chroma", collection_name="keep_test", client=client)
    assert store.upsert_chunks([_chunk("existing", 384)]) == 1

    # Lote com dimensoes misturadas falha antes de tocar a colecao.
    with pytest.raises(ValueError, match="inconsistentes"):
        store.upsert_chunks([_chunk("a", 384), _chunk("b", 768)])
    assert client.deleted_collections == []
    assert store.count() == 1

    # InvalidArgumentError nao relacionado a dimensao propaga sem reset.
    error_to_raise = InvalidArgumentError("Expected metadata value to be str")
    with pytest.raises(InvalidArgumentError, match="metadata"):
        store.upsert_chunks([_chunk("bad_meta", 384)])
    assert client.deleted_collections == []
    assert store.count() == 1

    # Erro generico de runtime tambem propaga sem reset.
    error_to_raise = RuntimeError("disk full")
    with pytest.raises(RuntimeError, match="disk full"):
        store.upsert_chunks([_chunk("io_err", 384)])
    assert client.deleted_collections == []
    assert store.count() == 1
