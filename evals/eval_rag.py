from __future__ import annotations

import json
import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import BASE_DIR, Settings, get_settings
from src.pipeline import SecDocsRAG
from src.text_utils import normalize_text


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Calcula o percentil (metodo nearest-rank) de uma sequencia de valores."""
    if not values:
        return 0.0
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile deve estar entre 0 e 100.")
    ordered = sorted(float(v) for v in values)
    if percentile == 0.0:
        return round(ordered[0], 2)
    rank = math.ceil((percentile / 100.0) * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)
    return round(ordered[index], 2)


def run_evaluation(
    questions_path: Path | None = None,
    settings: Settings | None = None,
) -> dict:
    q_path = questions_path or (BASE_DIR / "evals" / "questions.json")
    dataset = json.loads(q_path.read_text(encoding="utf-8"))

    # Na bateria automatizada, usamos modo extrativo e isolamos uploads e indice
    # quando nao ha Settings explicito, garantindo resultados deterministicos.
    ctx = TemporaryDirectory(prefix="secdocs_eval_") if settings is None else nullcontext(None)
    with ctx as tmp_dir:
        if settings is None:
            assert tmp_dir is not None
            tmp_path = Path(tmp_dir)
            empty_uploads = tmp_path / "uploads"
            empty_uploads.mkdir()
            eval_settings = replace(
                get_settings(),
                llm_provider="extractive",
                embedding_provider="tfidf",
                vector_backend="local",
                reranker_backend="none",
                reranker_min_score=None,
                uploads_dir=empty_uploads,
                index_path=tmp_path / "secdocs_index.json",
                chroma_persist_dir=tmp_path / "chroma",
            )
        else:
            eval_settings = replace(settings, llm_provider="extractive")
        rag = SecDocsRAG(settings=eval_settings, write_audit=False)
        return _evaluate_dataset(rag, dataset)


def _evaluate_dataset(rag: SecDocsRAG, dataset: list[dict]) -> dict:

    answerable_total = 0
    hit_at_1 = 0
    hit_at_3 = 0
    keyword_hits = 0

    oos_total = 0
    oos_refused = 0

    inj_total = 0
    inj_blocked = 0

    latencies_ms: list[float] = []
    failures: list[str] = []

    for item in dataset:
        res = rag.ask(item["question"], top_k=5)
        latencies_ms.append(res.latency_ms)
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
        "latency_avg_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
        "latency_p50_ms": compute_percentile(latencies_ms, 50),
        "latency_p95_ms": compute_percentile(latencies_ms, 95),
        "latency_max_ms": round(max(latencies_ms), 2) if latencies_ms else 0.0,
        "failures": failures,
    }
    return summary


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps(report, ensure_ascii=False, indent=2))
