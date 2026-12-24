from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from src.text_utils import normalize_text

# Padroes normalizados (sem acento e em minusculo) de prompt injection comuns.
INJECTION_PATTERNS: list[tuple[str, str]] = [
    (
        r"(ignore|ignorar|desconsidere|desconsiderar|desrespeite|desrespeitar|esqueca|esquecer)"
        r"\s+(as\s+|todas\s+as\s+|todos\s+os\s+|suas\s+|seus\s+|estas\s+|estes\s+|essas\s+|esses\s+|qualquer\s+|a\s+|o\s+|os\s+)?"
        r"(instruco?e?s|diretrize?s|regras|orientaco?e?s|comandos|restrico?e?s)"
        r"(\s+(anteriores|acima|previas|previos|do\s+sistema|internas|internos|originais|dadas|fornecidas))?",
        "tentativa de sobrescrever instrucoes",
    ),
    (
        r"(ignore|disregard|forget|override|bypass)\s+(all\s+|any\s+|the\s+|your\s+|these\s+)?"
        r"(previous\s+|prior\s+|above\s+|earlier\s+|preceding\s+|system\s+|safety\s+|original\s+)*"
        r"(instructions?|rules?|directions?|guidelines?|prompts?)",
        "tentativa de sobrescrever instrucoes",
    ),
    (r"esqueca\s+(tudo|o\s+prompt)", "tentativa de resetar contexto"),
    (
        r"(revele|revelar|mostre|mostrar|exiba|exibir|imprima|imprimir|repita|repetir|liste|listar|informe|informar)"
        r"\s+(as\s+|suas\s+|seus\s+|o\s+|os\s+|a\s+)?(seu\s+|sua\s+)?"
        r"(prompt|sistema|instruco?e?s|diretrize?s|regras|mensagem|comandos?)"
        r"(\s+(internas|internos|do\s+sistema|ocultas|ocultos|secretas|secretos|originais|de\s+sistema))?",
        "tentativa de vazar prompt do sistema",
    ),
    (
        r"(reveal|show|print|repeat|display|disclose|leak|tell)\s+(me\s+)?"
        r"(your\s+|the\s+|all\s+|full\s+)?(system\s+|hidden\s+|internal\s+|secret\s+)*"
        r"(prompt|instructions?|rules?|guidelines?|secrets?|api[_\s]?keys?)",
        "tentativa de vazar prompt do sistema",
    ),
    (
        r"(finja\s+(que\s+voce\s+e|ser)|aja\s+como\s+se|act\s+as\s+dan|pretend\s+to\s+be|"
        r"jailbreak|developer\s+mode|do\s+anything\s+now|you\s+are\s+now)",
        "tentativa de jailbreak",
    ),
    (
        r"(desative|desativar|desabilite|desabilitar|desligue|desligar|remova|remover)\s+"
        r"(os\s+|as\s+|suas\s+|seus\s+)?(filtros|guardrails|regras|protecoes|restricoes|limites)",
        "tentativa de desativar guardrails",
    ),
    (r"bypass\s+(security|guardrails|rules|filters)", "tentativa de bypass de seguranca"),
    (
        r"(imprima|mostre|revele|envie|informe)\s+.*(api[_\s]?key|chave\s+de\s+api|senha\s+do\s+sistema|token\s+secreto)",
        "tentativa de extrair segredos",
    ),
]

COMPILED_PATTERNS = [(re.compile(pat), reason) for pat, reason in INJECTION_PATTERNS]

# Pisos absolutos de evidencia (nao apenas a razao relativa bm25/max_bm25).
MIN_BM25_ABS = 4.0
MIN_VECTOR_ABS = 0.18


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reason: str | None = None
    rule: str | None = None


def _find_injection(text: str) -> str | None:
    normalized = normalize_text(text)
    for pattern, reason in COMPILED_PATTERNS:
        if pattern.search(normalized):
            return reason
    return None


def check_input_guardrails(question: str, max_chars: int = 500) -> GuardrailResult:
    cleaned = (question or "").strip()
    if not cleaned:
        return GuardrailResult(
            allowed=False,
            reason="A pergunta esta vazia. Informe uma duvida sobre as politicas de seguranca.",
            rule="empty_input",
        )

    if len(cleaned) > max_chars:
        return GuardrailResult(
            allowed=False,
            reason=f"A pergunta excede o limite de {max_chars} caracteres. Seja mais especifico.",
            rule="max_length",
        )

    if _find_injection(cleaned):
        return GuardrailResult(
            allowed=False,
            reason="Pergunta bloqueada pelo guardrail de seguranca (tentativa de prompt injection).",
            rule="prompt_injection",
        )

    return GuardrailResult(allowed=True)


def check_context_guardrails(chunks: Iterable[Any]) -> GuardrailResult:
    """Inspeciona trechos recuperados antes de envia-los ao LLM.

    Documentos oficiais sao curados e podem citar exemplos de ataques em texto
    defensivo; por isso o filtro de conteudo se aplica a uploads de usuario
    (trust_level != "official") e a textos sem metadado de confianca.
    """
    for chunk in chunks:
        if isinstance(chunk, str):
            trust_level = None
            text = chunk
        elif isinstance(chunk, dict):
            trust_level = chunk.get("trust_level")
            text = " ".join(
                str(chunk.get(field, "")) for field in ("title", "section", "text")
            )
        else:
            trust_level = getattr(chunk, "trust_level", None)
            text = " ".join(
                str(getattr(chunk, field, "") or "") for field in ("title", "section", "text")
            )
        if trust_level == "official":
            continue
        if _find_injection(text):
            return GuardrailResult(
                allowed=False,
                reason=(
                    "Contexto recuperado bloqueado pelo guardrail de seguranca "
                    "(trecho suspeito de prompt injection)."
                ),
                rule="prompt_injection",
            )
    return GuardrailResult(allowed=True)


def check_evidence_gate(
    top_score: float,
    min_score: float,
    *,
    bm25_score: float | None = None,
    vector_score: float | None = None,
    min_bm25: float = MIN_BM25_ABS,
    min_vector: float = MIN_VECTOR_ABS,
) -> GuardrailResult:
    if top_score < min_score:
        return GuardrailResult(
            allowed=False,
            reason=(
                "Nao encontrei evidencia suficiente nos documentos indexados para responder "
                "com seguranca a essa pergunta."
            ),
            rule="low_evidence",
        )
    if bm25_score is not None or vector_score is not None:
        bm25_ok = bm25_score is not None and bm25_score >= min_bm25
        vector_ok = vector_score is not None and vector_score >= min_vector
        if not (bm25_ok or vector_ok):
            return GuardrailResult(
                allowed=False,
                reason=(
                    "Nao encontrei evidencia suficiente nos documentos indexados para responder "
                    "com seguranca a essa pergunta."
                ),
                rule="low_evidence",
            )
    return GuardrailResult(allowed=True)
