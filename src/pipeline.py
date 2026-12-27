from __future__ import annotations

import time
from dataclasses import asdict, dataclass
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


@dataclass(frozen=True)
class AskResponse:
    answer: str
    refused: bool
    refusal_reason: str | None
    confidence: float
    provider_used: str
    latency_ms: float
    citations: list[Citation]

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

        input_check = check_input_guardrails(question, max_chars=self.settings.max_question_chars)
        if not input_check.allowed:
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
            )

        chunks = self.retriever.search(question, top_k=top_k)
        top = chunks[0] if chunks else None
        top_score = top.score if top else 0.0

        context_check = check_context_guardrails(chunks)
        if not context_check.allowed:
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
            )

        if top is not None and top.reranker_score is not None:
            gate_score = max(c.score for c in chunks)
            gate_bm25 = max(c.bm25_score for c in chunks)
            gate_vector = max(c.vector_score for c in chunks)
        else:
            gate_score = top_score
            gate_bm25 = top.bm25_score if top else None
            gate_vector = top.vector_score if top else None

        evidence_check = check_evidence_gate(
            gate_score,
            self.settings.min_confidence_score,
            bm25_score=gate_bm25,
            vector_score=gate_vector,
            min_bm25=self.settings.min_bm25_score,
            min_vector=self.settings.min_vector_score,
        )
        if not evidence_check.allowed:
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
            )

        answer_text, provider_used = generate_answer(question, chunks, self.settings)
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
        )
