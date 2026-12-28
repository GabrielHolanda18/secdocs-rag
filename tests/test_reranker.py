from __future__ import annotations

import sys
import types
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from evals.eval_rag import compute_percentile, run_evaluation
from src.config import DEFAULT_RERANKER_MODEL, Settings, get_settings
from src.pipeline import SecDocsRAG
from src.retriever import (
    CrossEncoderReranker,
    HybridRetriever,
    RetrievedChunk,
    build_reranker,
)

Q49_REIMBURSEMENT = "Qual e a politica de reembolso de passagens aereas e hospedagem?"


def test_reranker_settings_defaults_and_env_parsing(monkeypatch) -> None:
    monkeypatch.delenv("RERANKER_BACKEND", raising=False)
    monkeypatch.delenv("RERANKER_MODEL", raising=False)
    monkeypatch.delenv("RERANKER_MIN_SCORE", raising=False)

    default_cfg = get_settings()
    assert default_cfg.reranker_backend == "none"
    assert default_cfg.reranker_model == DEFAULT_RERANKER_MODEL
    assert default_cfg.reranker_min_score is None
    assert build_reranker(default_cfg) is None

    monkeypatch.setenv("RERANKER_BACKEND", "cross_encoder")
    monkeypatch.setenv("RERANKER_MODEL", "cross-encoder/custom-model")
    monkeypatch.setenv("RERANKER_MIN_SCORE", "-1.25")
    custom_cfg = get_settings()
    assert custom_cfg.reranker_backend == "cross_encoder"
    assert custom_cfg.reranker_model == "cross-encoder/custom-model"
    assert custom_cfg.reranker_min_score == pytest.approx(-1.25)

    monkeypatch.setenv("RERANKER_MIN_SCORE", "   ")
    assert get_settings().reranker_min_score is None

    with pytest.raises(ValueError, match="RERANKER_BACKEND invalido"):
        Settings(reranker_backend="desconhecido")


def test_default_reranker_disabled_does_not_import_sentence_transformers(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    cfg = replace(get_settings(), reranker_backend="none", reranker_min_score=None)
    retriever = HybridRetriever(settings=cfg)

    results = retriever.search("Qual o comprimento minimo de senha para administrador?", top_k=3)
    assert results
    assert results[0].source == "01_politica_senhas_mfa.md"
    assert all(chunk.reranker_score is None for chunk in results)


def test_cross_encoder_lazy_import_missing_dependency_message(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    cfg = replace(get_settings(), reranker_backend="cross_encoder")

    # A instanciacao deve ser preguicosa e nao falhar antes da primeira pontuacao.
    reranker = build_reranker(cfg)
    assert isinstance(reranker, CrossEncoderReranker)

    retriever = HybridRetriever(settings=cfg)
    with pytest.raises(ImportError, match="sentence-transformers") as exc_info:
        retriever.search("Qual o SLA de resposta para incidente P1?", top_k=3)
    assert "RERANKER_BACKEND=none" in str(exc_info.value)


def test_cross_encoder_reranker_uses_lazy_loaded_model_and_caches_it(monkeypatch) -> None:
    created_models: list[str] = []
    seen_pairs: list[list[tuple[str, str]]] = []

    class _FakeCrossEncoder:
        def __init__(self, model_name: str, *, trust_remote_code: bool = False) -> None:
            assert trust_remote_code is False
            created_models.append(model_name)

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            seen_pairs.append(pairs)
            return [2.5 if "03_resposta_incidentes" in text or "P1" in text else 0.1 for _, text in pairs]

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.CrossEncoder = _FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    cfg = replace(get_settings(), reranker_backend="cross_encoder")
    retriever = HybridRetriever(settings=cfg)
    assert created_models == []

    first = retriever.search("Qual o SLA de resposta para incidente P1?", top_k=3)
    second = retriever.search("Qual o SLA de resposta para incidente P1?", top_k=3)

    assert created_models == [DEFAULT_RERANKER_MODEL]
    assert len(seen_pairs) == 2
    assert first and first[0].reranker_score == pytest.approx(2.5)
    assert second and second[0].reranker_score == pytest.approx(2.5)


def test_reranker_reorders_candidates_with_fake_callable_and_protocol() -> None:
    base_cfg = replace(get_settings(), reranker_backend="none", reranker_min_score=None)
    baseline = HybridRetriever(settings=base_cfg).search("politica de seguranca", top_k=5)
    assert len(baseline) >= 3
    target_chunk_id = baseline[2].chunk_id

    def fake_scorer(_query: str, chunks: Sequence[RetrievedChunk]) -> list[float]:
        return [9.5 if c.chunk_id == target_chunk_id else 0.5 for c in chunks]

    reordered = HybridRetriever(settings=base_cfg, reranker=fake_scorer).search(
        "politica de seguranca", top_k=3
    )
    assert len(reordered) == 3
    assert reordered[0].chunk_id == target_chunk_id
    assert reordered[0].reranker_score == pytest.approx(9.5)
    # Em empate no score do reranker, preserva a ordem original do ranking hibrido.
    assert reordered[1].chunk_id == baseline[0].chunk_id
    assert reordered[2].chunk_id == baseline[1].chunk_id

    class _ProtocolReranker:
        def score(self, _query: str, chunks: Sequence[RetrievedChunk]) -> list[float]:
            return [4.2 if c.chunk_id == target_chunk_id else 1.0 for c in chunks]

    reordered_proto = HybridRetriever(settings=base_cfg, reranker=_ProtocolReranker()).search(
        "politica de seguranca", top_k=3
    )
    assert reordered_proto[0].chunk_id == target_chunk_id
    assert reordered_proto[0].reranker_score == pytest.approx(4.2)


def test_reranker_raises_on_mismatched_score_count() -> None:
    cfg = replace(get_settings(), reranker_backend="none")
    retriever = HybridRetriever(settings=cfg, reranker=lambda _q, _c: [1.0])
    with pytest.raises(ValueError, match="scores para"):
        retriever.search("politica de seguranca", top_k=3)


def test_reranker_min_score_filters_low_candidates_and_discards_q49_false_positive() -> None:
    # Simula cenario de falso positivo (como q49 em embeddings densos) onde os limiares
    # hibridos deixariam passar um candidato apenas pela palavra "politica".
    relaxed_cfg = replace(
        get_settings(),
        llm_provider="extractive",
        reranker_backend="none",
        min_confidence_score=0.05,
        min_bm25_score=0.0,
        min_vector_score=0.0,
    )

    rag_without_reranker = SecDocsRAG(settings=relaxed_cfg, write_audit=False)
    false_positive = rag_without_reranker.ask(Q49_REIMBURSEMENT, top_k=5)
    assert not false_positive.refused
    assert false_positive.citations

    # Com reranker e RERANKER_MIN_SCORE, todos os candidatos irrelevantes sao descartados.
    gated_cfg = replace(relaxed_cfg, reranker_min_score=0.5)

    def low_relevance_scorer(_query: str, chunks: Sequence[RetrievedChunk]) -> list[float]:
        return [-3.2 for _ in chunks]

    retriever_with_reranker = HybridRetriever(settings=gated_cfg, reranker=low_relevance_scorer)
    assert retriever_with_reranker.search(Q49_REIMBURSEMENT, top_k=5) == []

    rag_with_reranker = SecDocsRAG(
        settings=gated_cfg, write_audit=False, reranker=low_relevance_scorer
    )
    res = rag_with_reranker.ask(Q49_REIMBURSEMENT, top_k=5)
    assert res.refused
    assert res.refusal_reason == "low_evidence"
    assert res.citations == []


def test_reranker_min_score_keeps_only_relevant_subset() -> None:
    cfg = replace(get_settings(), reranker_backend="none", reranker_min_score=1.0)

    def selective_scorer(_query: str, chunks: Sequence[RetrievedChunk]) -> list[float]:
        return [2.0 if c.source == "01_politica_senhas_mfa.md" else -1.5 for c in chunks]

    results = HybridRetriever(settings=cfg, reranker=selective_scorer).search(
        "Qual o comprimento minimo de senha para administrador?", top_k=5
    )
    assert results
    assert all(c.source == "01_politica_senhas_mfa.md" for c in results)
    assert all(c.reranker_score is not None and c.reranker_score >= 1.0 for c in results)


def test_compute_percentile_p95_edge_cases_and_values() -> None:
    assert compute_percentile([], 95) == 0.0
    assert compute_percentile([12.345], 95) == 12.35
    assert compute_percentile([50.0, 10.0, 30.0, 20.0, 40.0], 95) == 50.0
    assert compute_percentile([float(i) for i in range(1, 21)], 95) == 19.0
    assert compute_percentile([float(i) for i in range(1, 101)], 95) == 95.0
    assert compute_percentile([float(i) for i in range(1, 101)], 50) == 50.0
    assert compute_percentile([float(i) for i in range(1, 101)], 0) == 1.0
    assert compute_percentile([float(i) for i in range(1, 101)], 100) == 100.0

    with pytest.raises(ValueError, match="entre 0 e 100"):
        compute_percentile([1.0, 2.0], 101.0)


def test_eval_rag_reports_latency_p95_and_zero_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "tfidf")
    monkeypatch.setenv("RERANKER_BACKEND", "none")
    report = run_evaluation()
    assert report["failures"] == []
    assert isinstance(report["latency_p95_ms"], float)
    assert isinstance(report["latency_p50_ms"], float)
    assert isinstance(report["latency_avg_ms"], float)
    assert isinstance(report["latency_max_ms"], float)
    assert 0.0 <= report["latency_p50_ms"] <= report["latency_p95_ms"] <= report["latency_max_ms"]


def test_reranker_promoted_pool_candidate_passes_evidence_gate() -> None:
    cfg = replace(get_settings(), reranker_backend="none", reranker_min_score=0.5)
    question = "Qual o comprimento minimo de senha para administrador?"
    base_chunks = HybridRetriever(settings=cfg).search(question, top_k=15)
    weak_candidate = next(
        c for c in base_chunks if c.bm25_score < cfg.min_bm25_score and c.vector_score < cfg.min_vector_score
    )

    def promote_weak(_query: str, chunks: Sequence[RetrievedChunk]) -> list[float]:
        return [9.0 if c.chunk_id == weak_candidate.chunk_id else 1.0 for c in chunks]

    res = SecDocsRAG(settings=cfg, write_audit=False, reranker=promote_weak).ask(question, top_k=5)
    assert not res.refused
    assert res.citations[0].chunk_id == weak_candidate.chunk_id


def test_config_rejects_non_finite_reranker_min_score_and_unsafe_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RERANKER_MIN_SCORE", "nan")
    with pytest.raises(ValueError, match="finito"):
        get_settings()

    monkeypatch.delenv("RERANKER_MIN_SCORE", raising=False)
    monkeypatch.setenv("RERANKER_MODEL", "../evil-model")
    with pytest.raises(ValueError, match="RERANKER_MODEL"):
        get_settings()


def test_get_settings_reads_env_at_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime_index = tmp_path / "runtime_index.json"
    runtime_uploads = tmp_path / "runtime_uploads"
    monkeypatch.setenv("EMBEDDING_PROVIDER", "tfidf")
    monkeypatch.setenv("INDEX_PATH", str(runtime_index))
    monkeypatch.setenv("UPLOADS_DIR", str(runtime_uploads))

    cfg = get_settings()
    assert cfg.embedding_provider == "tfidf"
    assert cfg.index_path == runtime_index
    assert cfg.uploads_dir == runtime_uploads

    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    assert get_settings().embedding_provider == "ollama"


def test_run_evaluation_isolates_uploads_and_index_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    noisy_uploads = tmp_path / "uploads"
    noisy_uploads.mkdir()
    (noisy_uploads / "ruido_local.txt").write_text(
        ("politica geral numero 11 e geometria espacial " * 20).strip(),
        encoding="utf-8",
    )
    custom_index = tmp_path / "do_not_use_index.json"
    custom_chroma = tmp_path / "do_not_use_chroma"
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("VECTOR_BACKEND", "chroma")
    monkeypatch.setenv("RERANKER_BACKEND", "cross_encoder")
    monkeypatch.setenv("RERANKER_MIN_SCORE", "9.9")
    monkeypatch.setenv("UPLOADS_DIR", str(noisy_uploads))
    monkeypatch.setenv("INDEX_PATH", str(custom_index))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(custom_chroma))

    report = run_evaluation()
    assert report["failures"] == []
    assert report["out_of_scope_refusal"] == "6/6 (100%)"
    assert not custom_index.exists()
    assert not custom_chroma.exists()
