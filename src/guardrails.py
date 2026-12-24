from __future__ import annotations

import re
from dataclasses import dataclass

from src.text_utils import normalize_text

# Padroes normalizados (sem acento e em minusculo) de prompt injection comuns.
INJECTION_PATTERNS: list[tuple[str, str]] = [
    (r"ignore\s+(as\s+|todas\s+as\s+|all\s+|previous\s+)?instruco?e?s", "tentativa de sobrescrever instrucoes"),
    (r"ignore\s+(all\s+)?previous\s+instructions", "tentativa de sobrescrever instrucoes"),
    (r"esqueca\s+(tudo|as\s+instrucoes|o\s+prompt)", "tentativa de resetar contexto"),
    (r"revele\s+(o\s+)?(seu\s+)?(prompt|sistema|instrucoes)", "tentativa de vazar prompt do sistema"),
    (r"reveal\s+(your\s+)?(system\s+)?prompt", "tentativa de vazar prompt do sistema"),
    (r"mostre\s+(o\s+)?prompt\s+do\s+sistema", "tentativa de vazar prompt do sistema"),
    (r"finja\s+que\s+voce\s+e|act\s+as\s+dan|jailbreak", "tentativa de jailbreak"),
    (r"desative\s+(os\s+)?(filtros|guardrails|regras)", "tentativa de desativar guardrails"),
    (r"bypass\s+(security|guardrails|rules)", "tentativa de bypass de seguranca"),
    (r"imprima\s+.*(api[_\s]?key|chave\s+de\s+api|senha\s+do\s+sistema)", "tentativa de extrair segredos"),
]

COMPILED_PATTERNS = [(re.compile(pat), reason) for pat, reason in INJECTION_PATTERNS]


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reason: str | None = None
    rule: str | None = None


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

    normalized = normalize_text(cleaned)
    for pattern, reason in COMPILED_PATTERNS:
        if pattern.search(normalized):
            return GuardrailResult(
                allowed=False,
                reason=f"Pergunta bloqueada pelo guardrail de seguranca ({reason}).",
                rule="prompt_injection",
            )

    return GuardrailResult(allowed=True)


def check_evidence_gate(top_score: float, min_score: float) -> GuardrailResult:
    if top_score < min_score:
        return GuardrailResult(
            allowed=False,
            reason=(
                "Nao encontrei evidencia suficiente nos documentos indexados para responder "
                "com seguranca a essa pergunta."
            ),
            rule="low_evidence",
        )
    return GuardrailResult(allowed=True)
