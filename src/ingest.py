from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

from pypdf import PdfReader

from src.config import Settings, get_settings
from src.text_utils import compute_idf, tokenize, tfidf_vector

HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
SUPPORTED_EXTENSIONS = (".md", ".txt", ".pdf")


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


def parse_plain_text(
    text: str,
    source: str,
    section: str = "Conteudo",
    title: str | None = None,
    chunk_size: int = 900,
    overlap: int = 120,
    start_idx: int = 1,
) -> list[dict[str, Any]]:
    """Divide texto simples (TXT ou pagina de PDF) em trechos com sobreposicao."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n")).strip()
    if len(cleaned) < 35:
        return []

    doc_title = title or Path(source).stem.replace("_", " ").replace("-", " ").title()
    step = max(1, chunk_size - overlap)
    chunks: list[dict[str, Any]] = []
    chunk_idx = start_idx

    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            split_at = cleaned.rfind("\n\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at > start:
                end = split_at
        part = cleaned[start:end].strip()
        if len(part) >= 35:
            chunks.append(
                {
                    "chunk_id": f"{source}#c{chunk_idx}",
                    "doc_id": source,
                    "source": source,
                    "title": doc_title,
                    "section": section,
                    "text": part,
                }
            )
            chunk_idx += 1
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap if (end - overlap) > start else start + step)

    return chunks


def extract_pdf_chunks(path: Path) -> list[dict[str, Any]]:
    """Extrai texto de cada pagina do PDF preservando o numero da pagina na citacao."""
    reader = PdfReader(str(path))
    title = path.stem.replace("_", " ").replace("-", " ").title()
    all_chunks: list[dict[str, Any]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        page_chunks = parse_plain_text(
            page_text,
            source=path.name,
            section=f"Pagina {page_num}",
            title=title,
            start_idx=len(all_chunks) + 1,
        )
        all_chunks.extend(page_chunks)

    return all_chunks


def load_document_chunks(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".md":
        return parse_markdown_sections(path.read_text(encoding="utf-8"), path.name)
    if suffix == ".txt":
        return parse_plain_text(path.read_text(encoding="utf-8"), path.name)
    if suffix == ".pdf":
        return extract_pdf_chunks(path)
    return []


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

    doc_files = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    all_chunks: list[dict[str, Any]] = []
    for path in doc_files:
        all_chunks.extend(load_document_chunks(path))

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
        "doc_count": len(doc_files),
        "chunk_count": len(all_chunks),
        "avg_doc_len": avg_dl,
        "idf": idf,
        "chunks": all_chunks,
    }

    cfg.index_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.index_path.write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "embedding_provider": embedding_provider_used,
        "doc_count": len(doc_files),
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
