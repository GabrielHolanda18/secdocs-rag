from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from src.config import Settings, get_settings
from src.ingest import build_index, fetch_ollama_embedding
from src.text_utils import dense_cosine, normalize_text, sparse_cosine, tokenize, tfidf_vector

_CONCEPTUAL_QUERY_RE = re.compile(
    r"\b(?:o\s+que\s+e|oque\s+e|o\s+que\s+sao|defina|definicao|conceito|significa|explique)\b"
)
_DEFINITION_TEXT_RE = re.compile(
    r"\b(?:e\s+definid[oa]\s+como|define-se|definicao|consiste\s+em|refere-se|corresponde\s+a|trata-se\s+de|significa)\b"
)

# Sinonimos comuns em portugues aplicados apenas na expansao da consulta
# (nao exige reindexacao e melhora recall lexical em parafrases).
_QUERY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "repetir": ("reutilizar",),
    "reusar": ("reutilizar",),
    "antig": ("anterior",),
    "passad": ("anterior",),
    "travar": ("bloquear",),
    "trancar": ("bloquear",),
    "deletar": ("excluir",),
    "apagar": ("excluir",),
}


def _expand_query_tokens(query_tokens: list[str]) -> list[str]:
    expanded = list(query_tokens)
    seen = set(expanded)
    for tok in query_tokens:
        for syn in _QUERY_SYNONYMS.get(tok, ()):
            for syn_tok in tokenize(syn):
                if syn_tok not in seen:
                    expanded.append(syn_tok)
                    seen.add(syn_tok)
    return expanded


def _matched_query_terms(query_tokens: set[str], target_tokens: set[str]) -> int:
    matched = 0
    for tok in query_tokens:
        if tok in target_tokens:
            matched += 1
            continue
        syns = _QUERY_SYNONYMS.get(tok, ())
        if any(s_tok in target_tokens for syn in syns for s_tok in tokenize(syn)):
            matched += 1
    return matched


def calibrate_dense_similarity(cosine: float, baseline: float) -> float:
    """Converte cosseno denso em relevancia 0..1 descontando o piso de ruido.

    Embeddings densos (ex.: nomic-embed-text) tem cosseno alto mesmo para textos
    sem relacao; subtrair o baseline alinha a escala aos limiares calibrados para
    TF-IDF (onde textos sem relacao ficam perto de zero).
    """
    denominator = 1.0 - baseline
    if denominator <= 0.0:
        return max(0.0, cosine)
    return max(0.0, min(1.0, (cosine - baseline) / denominator))


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    section: str
    text: str
    score: float
    bm25_score: float
    vector_score: float
    trust_level: str = "unknown"
    reranker_score: float | None = None


class Reranker(Protocol):
    """Interface minima para rerankers plugaveis sobre candidatos recuperados."""

    def score(self, query: str, chunks: Sequence[RetrievedChunk]) -> Sequence[float]: ...


RerankerScorer = Callable[[str, Sequence[RetrievedChunk]], Sequence[float]]


class CrossEncoderReranker:
    """Reranker cross-encoder local opcional com importacao preguicosa."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "O backend de reranker 'cross_encoder' requer o pacote opcional "
                    "'sentence-transformers'. Instale com `pip install sentence-transformers` "
                    "ou mantenha RERANKER_BACKEND=none."
                ) from exc
            self._model = CrossEncoder(self.model_name, trust_remote_code=False)
        return self._model

    def score(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[float]:
        if not chunks:
            return []
        model = self._get_model()
        pairs = [(query, f"{c.title} - {c.section}\n{c.text}") for c in chunks]
        raw_scores = model.predict(pairs)
        return [float(s) for s in raw_scores]


def build_reranker(settings: Settings) -> Reranker | None:
    """Instancia o reranker configurado em Settings sem carregar dependencias no padrao none."""
    backend = settings.reranker_backend
    if backend == "none":
        return None
    if backend == "cross_encoder":
        return CrossEncoderReranker(settings.reranker_model)
    raise ValueError(
        f"RERANKER_BACKEND invalido: {backend!r}. Use 'none' ou 'cross_encoder'."
    )


class HybridRetriever:
    """Busca hibrida combinando BM25 + similaridade vetorial via RRF e reranking leve."""

    def __init__(
        self,
        settings: Settings | None = None,
        reranker: Reranker | RerankerScorer | None = None,
        *,
        vector_store: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._reranker: Reranker | RerankerScorer | None = (
            reranker if reranker is not None else build_reranker(self.settings)
        )
        self.index: dict[str, Any] | None = None
        self.vector_store: Any | None = None
        if self.settings.vector_backend == "chroma":
            from src.vector_store import ChromaVectorStore

            self.vector_store = vector_store or ChromaVectorStore.from_settings(self.settings)
        self._load_or_build()

    def _load_or_build(self) -> None:
        if not self.settings.index_path.exists():
            if self.vector_store is not None:
                build_index(self.settings, vector_store=self.vector_store)
            else:
                build_index(self.settings)
        self.index = json.loads(self.settings.index_path.read_text(encoding="utf-8"))
        if self.vector_store is not None and self.index.get("chunks"):
            if hasattr(self.vector_store, "count") and self.vector_store.count() == 0:
                try:
                    self.vector_store.upsert_chunks(self.index["chunks"])
                except ImportError:
                    raise
                except Exception:
                    pass

    def reload(self) -> None:
        if self.vector_store is not None:
            self.vector_store.refresh()
        self._load_or_build()

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        assert self.index is not None
        chunks = self.index["chunks"]
        n_docs = len(chunks)
        avg_dl = self.index["avg_doc_len"] or 1.0

        # Frequencia de documento para cada termo da consulta.
        df: dict[str, int] = {}
        for term in set(query_tokens):
            df[term] = sum(1 for c in chunks if term in c["tokens"])

        scores: list[float] = []
        for chunk in chunks:
            tokens = chunk["tokens"]
            dl = len(tokens)
            counts = Counter(tokens)
            score = 0.0
            for term in query_tokens:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                term_df = df.get(term, 0)
                idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * (freq * (k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def _chroma_vector_scores(self, query: str, use_dense: bool) -> list[float] | None:
        assert self.index is not None
        assert self.vector_store is not None
        chunks = self.index["chunks"]
        if not chunks:
            return []

        if use_dense:
            try:
                q_vec = fetch_ollama_embedding(
                    query,
                    self.settings.ollama_base_url,
                    self.settings.ollama_embed_model,
                    timeout_s=self.settings.request_timeout_s,
                )
            except Exception:
                return None
            hits = self.vector_store.search(
                query_embedding=q_vec,
                top_k=len(chunks),
            )
            score_by_id = {
                hit.chunk_id: calibrate_dense_similarity(
                    hit.score,
                    self.settings.dense_cosine_baseline,
                )
                for hit in hits
            }
            return [score_by_id.get(c["chunk_id"], 0.0) for c in chunks]

        try:
            hits = self.vector_store.search(query_text=query, top_k=len(chunks))
        except ImportError:
            raise
        except Exception:
            return None
        if not hits:
            return None
        score_by_id = {
            hit.chunk_id: calibrate_dense_similarity(
                hit.score,
                self.settings.dense_cosine_baseline,
            )
            for hit in hits
        }
        return [score_by_id.get(c["chunk_id"], 0.0) for c in chunks]

    def _vector_scores(self, query: str, query_tokens: list[str]) -> list[float]:
        assert self.index is not None
        chunks = self.index["chunks"]
        idf = self.index["idf"]
        use_dense = (
            self.index.get("embedding_provider") == "ollama"
            and all(c.get("dense_embedding") for c in chunks)
        )

        if self.settings.vector_backend == "chroma" and self.vector_store is not None:
            chroma_scores = self._chroma_vector_scores(query, use_dense=use_dense)
            if chroma_scores is not None:
                return chroma_scores
            q_tfidf = tfidf_vector(query_tokens, idf)
            return [sparse_cosine(q_tfidf, c["tfidf"]) for c in chunks]

        if use_dense:
            try:
                q_vec = fetch_ollama_embedding(
                    query,
                    self.settings.ollama_base_url,
                    self.settings.ollama_embed_model,
                    timeout_s=self.settings.request_timeout_s,
                )
                return [
                    calibrate_dense_similarity(
                        dense_cosine(q_vec, c["dense_embedding"]),
                        self.settings.dense_cosine_baseline,
                    )
                    for c in chunks
                ]
            except Exception:
                pass

        q_tfidf = tfidf_vector(query_tokens, idf)
        return [sparse_cosine(q_tfidf, c["tfidf"]) for c in chunks]

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        assert self.index is not None
        k = top_k or self.settings.top_k
        chunks = self.index["chunks"]
        if not chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        search_tokens = _expand_query_tokens(query_tokens)
        bm25 = self._bm25_scores(search_tokens)
        vec = self._vector_scores(query, search_tokens)

        max_bm25 = max(bm25) if bm25 else 0.0
        max_vec = max(vec) if vec else 0.0
        if max_bm25 == 0.0 and max_vec == 0.0:
            return []

        # Reciprocal Rank Fusion (RRF) para combinar rankings distintos de forma estavel.
        bm25_order = sorted(range(len(chunks)), key=lambda i: bm25[i], reverse=True)
        vec_order = sorted(range(len(chunks)), key=lambda i: vec[i], reverse=True)
        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
        vec_rank = {idx: rank for rank, idx in enumerate(vec_order, start=1)}

        rrf_k = 60.0
        q_set = set(query_tokens)
        is_conceptual = bool(_CONCEPTUAL_QUERY_RE.search(normalize_text(query)))
        scored_with_rank: list[tuple[float, RetrievedChunk]] = []

        for idx, chunk in enumerate(chunks):
            rrf = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + vec_rank[idx]))
            norm_bm25 = (bm25[idx] / max_bm25) if max_bm25 > 0 else 0.0
            norm_vec = max(0.0, vec[idx])

            # Reranking leve: bonus por correspondencia direta no titulo/secao.
            header_tokens = set(tokenize(f"{chunk['title']} {chunk['section']}"))
            chunk_tokens = set(chunk["tokens"])
            header_overlap = (_matched_query_terms(q_set, header_tokens) / len(q_set)) if q_set else 0.0
            term_coverage = (_matched_query_terms(q_set, chunk_tokens) / len(q_set)) if q_set else 0.0
            trust_level = str(chunk.get("trust_level", "unknown"))
            # Bonus de definicao atua apenas na ordenacao (nao infla o score exibido nem o gate)
            # e nao permite que user_upload ultrapasse politicas oficiais so por heuristica.
            def_bonus = (
                0.15
                if (
                    is_conceptual
                    and term_coverage > 0
                    and trust_level == "official"
                    and _DEFINITION_TEXT_RE.search(normalize_text(chunk["text"]))
                )
                else 0.0
            )

            # Score calibrado entre 0 e 1 para o gate de evidencia minima.
            combined = (
                0.45 * norm_vec
                + 0.25 * (norm_bm25 * term_coverage)
                + 0.20 * term_coverage
                + 0.10 * header_overlap
                + 0.50 * rrf
            )
            combined = min(1.0, combined)

            if bm25[idx] == 0.0 and vec[idx] <= 0.01:
                continue

            scored_with_rank.append(
                (
                    combined + def_bonus,
                    RetrievedChunk(
                        chunk_id=chunk["chunk_id"],
                        doc_id=chunk["doc_id"],
                        source=chunk["source"],
                        title=chunk["title"],
                        section=chunk["section"],
                        text=chunk["text"],
                        score=round(combined, 4),
                        bm25_score=round(bm25[idx], 4),
                        vector_score=round(vec[idx], 4),
                        trust_level=trust_level,
                    ),
                )
            )

        scored_with_rank.sort(key=lambda item: item[0], reverse=True)
        if self._reranker is None:
            return [item[1] for item in scored_with_rank[:k]]
        candidate_pool_size = max(k * 3, 15)
        candidates = [item[1] for item in scored_with_rank[:candidate_pool_size]]
        return self._apply_reranker(query, candidates, k)

    def _apply_reranker(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates or self._reranker is None:
            return candidates[:top_k]

        if callable(self._reranker):
            raw_scores = self._reranker(query, candidates)
        else:
            raw_scores = self._reranker.score(query, candidates)

        scores = [float(s) for s in raw_scores]
        if len(scores) != len(candidates):
            raise ValueError(
                f"Reranker retornou {len(scores)} scores para {len(candidates)} candidatos."
            )
        if any(not math.isfinite(s) for s in scores):
            raise ValueError("Reranker retornou score nao finito (NaN/Inf).")

        min_score = self.settings.reranker_min_score
        reranked: list[tuple[float, int, RetrievedChunk]] = []
        for orig_idx, (chunk, r_score) in enumerate(zip(candidates, scores)):
            if min_score is not None and r_score < min_score:
                continue
            reranked.append(
                (
                    r_score,
                    orig_idx,
                    replace(chunk, reranker_score=round(r_score, 4)),
                )
            )

        # Ordena por score do reranker (desc), preservando a ordem hibrida em caso de empate.
        reranked.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in reranked[:top_k]]
