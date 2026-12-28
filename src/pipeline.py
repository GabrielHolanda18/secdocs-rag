from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from src.audit import write_audit_event
from src.config import Settings, get_settings
from src.guardrails import check_context_guardrails, check_evidence_gate, check_input_guardrails
from src.llm import generate_answer
from src.retriever import HybridRetriever, Reranker, RerankerScorer


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str
    score: float
    excerpt: str
    trust_level: str = "unknown"
    bm25_score: float = 0.0
    vector_score: float = 0.0
    reranker_score: float | None = None


@dataclass(frozen=True)
class AskResponse:
    answer: str
    refused: bool
    refusal_reason: str | None
    confidence: float
    provider_used: str
    latency_ms: float
    citations: list[Citation]
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SecDocsRAG:
    def __init__(
        self,
        settings: Settings | None = None,
        write_audit: bool = True,
        reranker: Reranker | RerankerScorer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = HybridRetriever(self.settings, reranker=reranker)
        self.write_audit = write_audit

    def reload_index(self) -> None:
        self.retriever.reload()

    def ask(self, question: str, top_k: int | None = None) -> AskResponse:
        start = time.perf_counter()
        trace: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        input_check = check_input_guardrails(question, max_chars=self.settings.max_question_chars)
        input_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not input_check.allowed:
            trace.append(
                {
                    "step": "guardrail_entrada",
                    "label": "Guardrail de entrada",
                    "status": "blocked",
                    "duration_ms": input_ms,
                    "detail": f"Bloqueado pela regra '{input_check.rule}'.",
                }
            )
            latency_ms = (time.perf_counter() - start) * 1000.0
            if self.write_audit:
                write_audit_event(
                    self.settings.audit_log_path,
                    question=question,
                    decision="blocked",
                    rule=input_check.rule,
                    confidence=0.0,
                    sources=[],
                    provider_used="guardrail",
                    latency_ms=latency_ms,
                )
            return AskResponse(
                answer=input_check.reason or "Pergunta bloqueada.",
                refused=True,
                refusal_reason=input_check.rule,
                confidence=0.0,
                provider_used="guardrail",
                latency_ms=round(latency_ms, 2),
                citations=[],
                trace=trace,
            )
        trace.append(
            {
                "step": "guardrail_entrada",
                "label": "Guardrail de entrada",
                "status": "ok",
                "duration_ms": input_ms,
                "detail": "Pergunta aprovada (sem prompt injection nem excesso de tamanho).",
            }
        )

        t0 = time.perf_counter()
        chunks = self.retriever.search(question, top_k=top_k)
        search_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        top = chunks[0] if chunks else None
        top_score = top.score if top else 0.0
        reranker_active = self.retriever._reranker is not None
        actual_embed = (self.retriever.index or {}).get(
            "embedding_provider", self.settings.embedding_provider
        )
        rerank_name = (
            self.settings.reranker_backend
            if self.settings.reranker_backend != "none"
            else "custom"
        )
        if reranker_active and top is not None and top.reranker_score is not None:
            search_summary = (
                f"{len(chunks)} trecho(s) via BM25 + {self.settings.vector_backend}"
                f" ({actual_embed}), reordenados pelo reranker ({rerank_name}); "
                f"topo: score={top_score:.2f}, logit={top.reranker_score:.2f}."
            )
        else:
            rerank_suffix = f" + reranker ({rerank_name})" if reranker_active else ""
            search_summary = (
                f"{len(chunks)} trecho(s) via BM25 + {self.settings.vector_backend}"
                f" ({actual_embed}){rerank_suffix}; score do topo={top_score:.2f}."
            )
        trace.append(
            {
                "step": "busca_hibrida",
                "label": "Busca híbrida + reranking",
                "status": "ok" if chunks else "refused",
                "duration_ms": search_ms,
                "detail": search_summary,
            }
        )

        t0 = time.perf_counter()
        context_check = check_context_guardrails(chunks)
        ctx_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not context_check.allowed:
            trace.append(
                {
                    "step": "guardrail_contexto",
                    "label": "Guardrail de contexto",
                    "status": "blocked",
                    "duration_ms": ctx_ms,
                    "detail": f"Contexto bloqueado pela regra '{context_check.rule}'.",
                }
            )
            latency_ms = (time.perf_counter() - start) * 1000.0
            if self.write_audit:
                write_audit_event(
                    self.settings.audit_log_path,
                    question=question,
                    decision="blocked",
                    rule=context_check.rule,
                    confidence=top_score,
                    sources=[c.source for c in chunks[:2]],
                    provider_used="guardrail",
                    latency_ms=latency_ms,
                )
            return AskResponse(
                answer=context_check.reason or "Contexto bloqueado pelo guardrail de seguranca.",
                refused=True,
                refusal_reason=context_check.rule,
                confidence=round(top_score, 4),
                provider_used="guardrail",
                latency_ms=round(latency_ms, 2),
                citations=[],
                trace=trace,
            )
        trace.append(
            {
                "step": "guardrail_contexto",
                "label": "Guardrail de contexto",
                "status": "ok",
                "duration_ms": ctx_ms,
                "detail": "Trechos recuperados aprovados na checagem de segurança.",
            }
        )

        if top is not None and top.reranker_score is not None:
            gate_score = max(c.score for c in chunks)
            gate_bm25 = max(c.bm25_score for c in chunks)
            gate_vector = max(c.vector_score for c in chunks)
        else:
            gate_score = top_score
            gate_bm25 = top.bm25_score if top else None
            gate_vector = top.vector_score if top else None

        t0 = time.perf_counter()
        evidence_check = check_evidence_gate(
            gate_score,
            self.settings.min_confidence_score,
            bm25_score=gate_bm25,
            vector_score=gate_vector,
            min_bm25=self.settings.min_bm25_score,
            min_vector=self.settings.min_vector_score,
        )
        gate_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        bm25_txt = f"{gate_bm25:.2f}" if gate_bm25 is not None else "n/a"
        vec_txt = f"{gate_vector:.2f}" if gate_vector is not None else "n/a"
        gate_scope = (
            f" (máximos entre os {len(chunks)} candidatos reordenados)"
            if (top is not None and top.reranker_score is not None and len(chunks) > 1)
            else ""
        )
        if not evidence_check.allowed:
            trace.append(
                {
                    "step": "gate_evidencia",
                    "label": "Gate de evidência mínima",
                    "status": "refused",
                    "duration_ms": gate_ms,
                    "detail": (
                        f"Recusado ({evidence_check.rule}){gate_scope}: score={gate_score:.2f} "
                        f"(min {self.settings.min_confidence_score:.2f}), "
                        f"BM25={bm25_txt} (min {self.settings.min_bm25_score:.2f}), "
                        f"vetorial={vec_txt} (min {self.settings.min_vector_score:.2f})."
                    ),
                }
            )
            latency_ms = (time.perf_counter() - start) * 1000.0
            if self.write_audit:
                write_audit_event(
                    self.settings.audit_log_path,
                    question=question,
                    decision="refused",
                    rule=evidence_check.rule,
                    confidence=top_score,
                    sources=[c.source for c in chunks[:2]],
                    provider_used="guardrail",
                    latency_ms=latency_ms,
                )
            return AskResponse(
                answer=evidence_check.reason or "Evidencia insuficiente.",
                refused=True,
                refusal_reason=evidence_check.rule,
                confidence=round(top_score, 4),
                provider_used="guardrail",
                latency_ms=round(latency_ms, 2),
                citations=[],
                trace=trace,
            )
        trace.append(
            {
                "step": "gate_evidencia",
                "label": "Gate de evidência mínima",
                "status": "ok",
                "duration_ms": gate_ms,
                "detail": (
                    f"Aprovado{gate_scope}: score={gate_score:.2f} (≥ {self.settings.min_confidence_score:.2f}), "
                    f"BM25={bm25_txt}, vetorial={vec_txt}."
                ),
            }
        )

        t0 = time.perf_counter()
        answer_text, provider_used = generate_answer(question, chunks, self.settings)
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace.append(
            {
                "step": "geracao",
                "label": "Geração da resposta",
                "status": "ok",
                "duration_ms": gen_ms,
                "detail": f"Resposta montada via '{provider_used}' com {len(chunks)} fonte(s).",
            }
        )
        citations = [
            Citation(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                source=c.source,
                title=c.title,
                section=c.section,
                score=c.score,
                excerpt=c.text[:280].strip() + ("..." if len(c.text) > 280 else ""),
                trust_level=c.trust_level,
                bm25_score=c.bm25_score,
                vector_score=c.vector_score,
                reranker_score=c.reranker_score,
            )
            for c in chunks
        ]
        latency_ms = (time.perf_counter() - start) * 1000.0

        if self.write_audit:
            write_audit_event(
                self.settings.audit_log_path,
                question=question,
                decision="answered",
                rule=None,
                confidence=top_score,
                sources=list(dict.fromkeys(c.source for c in chunks)),
                provider_used=provider_used,
                latency_ms=latency_ms,
            )

        return AskResponse(
            answer=answer_text,
            refused=False,
            refusal_reason=None,
            confidence=round(top_score, 4),
            provider_used=provider_used,
            latency_ms=round(latency_ms, 2),
            citations=citations,
            trace=trace,
        )
