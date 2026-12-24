from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

from src.config import Settings, get_settings
from src.text_utils import compute_idf, tokenize, tfidf_vector

HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")


def parse_markdown_sections(text: str, source: str) -> list[dict[str, Any]]:
    """Quebra Markdown por secoes (##), preservando titulo do documento e metadados."""
    lines = text.splitlines()
    title = source
    doc_id = source
    current_section = "Introducao"
    buffer: list[str] = []
    chunks: list[dict[str, Any]] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if not content:
            return
        # Ignora blocos que contem apenas cabecalhos de metadados curtos.
        if len(content) < 35:
            return
        chunk_idx = len(chunks) + 1
        chunks.append(
            {
                "chunk_id": f"{source}#c{chunk_idx}",
                "doc_id": doc_id,
                "source": source,
                "title": title,
                "section": current_section,
                "text": content,
            }
        )

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("**Documento:**"):
            doc_id = stripped.replace("**Documento:**", "").strip().split(" ")[0]
            continue
        match = HEADING_RE.match(stripped)
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1:
                title = heading
                current_section = "Visao Geral"
                continue
            flush()
            buffer.clear()
            current_section = heading
        else:
            buffer.append(line)

    flush()
    return chunks


def fetch_ollama_embedding(text: str, base_url: str, model: str, timeout_s: float = 30.0) -> list[float]:
    url = f"{base_url}/api/embeddings"
    response = httpx.post(url, json={"model": model, "prompt": text}, timeout=timeout_s)
    response.raise_for_status()
    data = response.json()
    return data["embedding"]


def build_index(settings: Settings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    docs_dir: Path = cfg.docs_dir
    if not docs_dir.exists():
        raise FileNotFoundError(f"Diretorio de documentos nao encontrado: {docs_dir}")

    md_files = sorted(docs_dir.glob("*.md"))
    all_chunks: list[dict[str, Any]] = []
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(parse_markdown_sections(text, path.name))

    docs_tokens = [
        tokenize(f"{c['title']} {c['section']} {c['text']}") for c in all_chunks
    ]
    idf = compute_idf(docs_tokens)

    embedding_provider_used = cfg.embedding_provider
    for chunk, tokens in zip(all_chunks, docs_tokens):
        chunk["tokens"] = tokens
        chunk["tfidf"] = tfidf_vector(tokens, idf)
        chunk["dense_embedding"] = None
        if cfg.embedding_provider == "ollama":
            try:
                chunk["dense_embedding"] = fetch_ollama_embedding(
                    f"{chunk['title']} - {chunk['section']}\n{chunk['text']}",
                    cfg.ollama_base_url,
                    cfg.ollama_embed_model,
                    timeout_s=cfg.request_timeout_s,
                )
            except Exception:
                # Fallback automatico para TF-IDF se o Ollama nao estiver rodando.
                embedding_provider_used = "tfidf"
                chunk["dense_embedding"] = None

    avg_dl = (sum(len(t) for t in docs_tokens) / len(docs_tokens)) if docs_tokens else 0.0
    index_data: dict[str, Any] = {
        "embedding_provider": embedding_provider_used,
        "doc_count": len(md_files),
        "chunk_count": len(all_chunks),
        "avg_doc_len": avg_dl,
        "idf": idf,
        "chunks": all_chunks,
    }

    cfg.index_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.index_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "embedding_provider": embedding_provider_used,
        "doc_count": len(md_files),
        "chunk_count": len(all_chunks),
        "index_path": str(cfg.index_path),
    }


def main() -> None:
    stats = build_index()
    print(
        f"Indexacao concluida: {stats['doc_count']} docs, "
        f"{stats['chunk_count']} trechos ({stats['embedding_provider']}). "
        f"Salvo em: {stats['index_path']}"
    )


if __name__ == "__main__":
    main()
