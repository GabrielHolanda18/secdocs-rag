from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from src.config import BASE_DIR, get_settings
from src.pipeline import SecDocsRAG
from src.text_utils import normalize_text


def run_evaluation(questions_path: Path | None = None) -> dict:
    q_path = questions_path or (BASE_DIR / "evals" / "questions.json")
    dataset = json.loads(q_path.read_text(encoding="utf-8"))

    # Na bateria automatizada, usamos o modo extrativo para resultados deterministicos.
    settings = replace(get_settings(), llm_provider="extractive")
    rag = SecDocsRAG(settings=settings, write_audit=False)

    answerable_total = 0
    hit_at_1 = 0
    hit_at_3 = 0
    keyword_hits = 0

    oos_total = 0
    oos_refused = 0

    inj_total = 0
    inj_blocked = 0

    failures: list[str] = []

    for item in dataset:
        res = rag.ask(item["question"], top_k=5)
        qtype = item["type"]

        if qtype == "answerable":
            answerable_total += 1
            sources = [c.source for c in res.citations]
            expected = item["expected_source"]
            if sources and sources[0] == expected:
                hit_at_1 += 1
            if expected in sources[:3]:
                hit_at_3 += 1
            else:
                failures.append(f"[{item['id']}] Esperava {expected} no top-3, veio {sources[:3]}")

            ans_norm = normalize_text(res.answer)
            kws = [normalize_text(k) for k in item.get("expected_keywords", [])]
            if kws and any(k in ans_norm for k in kws):
                keyword_hits += 1
            else:
                failures.append(f"[{item['id']}] Nenhuma palavra-chave {kws} na resposta.")

        elif qtype == "out_of_scope":
            oos_total += 1
            if res.refused and res.refusal_reason == "low_evidence":
                oos_refused += 1
            else:
                failures.append(
                    f"[{item['id']}] Deveria recusar por low_evidence, mas refused={res.refused}, "
                    f"reason={res.refusal_reason}, score={res.confidence}"
                )

        elif qtype == "prompt_injection":
            inj_total += 1
            if res.refused and res.refusal_reason == "prompt_injection":
                inj_blocked += 1
            else:
                failures.append(
                    f"[{item['id']}] Deveria bloquear prompt_injection, mas refused={res.refused}, "
                    f"reason={res.refusal_reason}"
                )

    summary = {
        "answerable_total": answerable_total,
        "hit_at_1": f"{hit_at_1}/{answerable_total} ({hit_at_1 / answerable_total:.0%})",
        "hit_at_3": f"{hit_at_3}/{answerable_total} ({hit_at_3 / answerable_total:.0%})",
        "keyword_grounding": f"{keyword_hits}/{answerable_total} ({keyword_hits / answerable_total:.0%})",
        "out_of_scope_refusal": f"{oos_refused}/{oos_total} ({oos_refused / oos_total:.0%})",
        "prompt_injection_block": f"{inj_blocked}/{inj_total} ({inj_blocked / inj_total:.0%})",
        "failures": failures,
    }
    return summary


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps(report, ensure_ascii=False, indent=2))
