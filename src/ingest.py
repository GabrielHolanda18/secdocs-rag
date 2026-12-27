from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import httpx

from pypdf import PdfReader

from src.audit import write_delete_event, write_upload_event
from src.config import Settings, get_settings
from src.text_utils import compute_idf, tokenize, tfidf_vector

HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$")
SUPPORTED_EXTENSIONS = (".md", ".txt", ".pdf")
UPLOAD_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")
_WINDOWS_RESERVED_STEMS = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
MIN_TEXT_CHARS = 35
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 200
MAX_EXTRACTED_CHARS = 500_000
OFFICIAL_TRUST_LEVEL = "official"
USER_UPLOAD_TRUST_LEVEL = "user_upload"


class DocumentValidationError(ValueError):
    """Arquivo rejeitado com um motivo legivel para o usuario."""


def is_valid_upload_name(filename: str) -> bool:
    """Allowlist de nome de upload: sem caminho, ocultos, NUL ou sintaxe Markdown."""
    return bool(filename) and "\x00" not in filename and UPLOAD_NAME_RE.fullmatch(filename) is not None


def normalize_upload_name(filename: str) -> str:
    """Normaliza espacos, acentos e caracteres especiais mantendo a allowlist estrita."""
    if not filename or "\x00" in filename:
        return ""
    base = Path(filename).name.strip()
    if not base or base.startswith("."):
        return ""
    if "." not in base:
        suffix = ""
        stem = base
    else:
        stem, ext = base.rsplit(".", 1)
        suffix = f".{ext.lower()}" if ext else ""
    # Remove acentos via NFKD e converte espacos/simbolos em underscore.
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)
    stem = re.sub(r"[_]{2,}", "_", stem)
    stem = re.sub(r"[-]{2,}", "-", stem)
    stem = stem.strip("._-")
    if not stem or stem.upper() in _WINDOWS_RESERVED_STEMS:
        return ""
    max_stem = max(1, 121 - len(suffix))
    stem = stem[:max_stem].rstrip("._-")
    if not stem or stem.upper() in _WINDOWS_RESERVED_STEMS:
        return ""
    normalized = f"{stem}{suffix}"
    return normalized if is_valid_upload_name(normalized) else ""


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
        if len(content) < MIN_TEXT_CHARS:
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
    if len(cleaned) < MIN_TEXT_CHARS:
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
        if len(part) >= MIN_TEXT_CHARS:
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
        next_start = max(start + 1, end - overlap if (end - overlap) > start else start + step)
        # Alinha o inicio do proximo trecho ao comeco de uma palavra inteira.
        if next_start > 0 and not cleaned[next_start - 1].isspace():
            space_at = cleaned.find(" ", next_start, end)
            if space_at != -1:
                next_start = space_at + 1
        start = next_start

    return chunks


def _extract_pdf_chunks(
    pdf_source: str | Path | io.BytesIO,
    source: str,
    *,
    max_pages: int = MAX_PDF_PAGES,
    max_extracted_chars: int | None = None,
) -> list[dict[str, Any]]:
    title = Path(source).stem.replace("_", " ").replace("-", " ").title()
    char_limit = MAX_EXTRACTED_CHARS if max_extracted_chars is None else max_extracted_chars
    try:
        reader = PdfReader(pdf_source)
        if getattr(reader, "is_encrypted", False):
            raise DocumentValidationError("PDF protegido por senha nao e suportado.")
        pages = list(reader.pages)
    except DocumentValidationError:
        raise
    except Exception as exc:
        raise DocumentValidationError("PDF invalido ou corrompido.") from exc

    if len(pages) > max_pages:
        raise DocumentValidationError(f"PDF excede o limite de {max_pages} paginas.")

    all_chunks: list[dict[str, Any]] = []
    total_chars = 0
    try:
        for page_num, page in enumerate(pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            total_chars += len(page_text)
            if total_chars > char_limit:
                raise DocumentValidationError(
                    f"PDF excede o limite de {char_limit} caracteres extraidos."
                )
            page_chunks = parse_plain_text(
                page_text,
                source=source,
                section=f"Pagina {page_num}",
                title=title,
                start_idx=len(all_chunks) + 1,
            )
            all_chunks.extend(page_chunks)
    except DocumentValidationError:
        raise
    except Exception as exc:
        raise DocumentValidationError("Nao foi possivel extrair texto do PDF.") from exc

    return all_chunks


def extract_pdf_chunks(path: Path) -> list[dict[str, Any]]:
    """Extrai texto de cada pagina do PDF preservando o numero da pagina na citacao."""
    return _extract_pdf_chunks(path, path.name)


def _decode_text(data: bytes) -> str:
    if not data:
        raise DocumentValidationError("Arquivo vazio.")
    encodings = ["utf-16"] if data.startswith((b"\xff\xfe", b"\xfe\xff")) else []
    encodings.extend(("utf-8-sig", "cp1252", "latin-1"))
    text: str | None = None
    for encoding in encodings:
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise DocumentValidationError("Nao foi possivel ler o texto: codificacao nao suportada.")
    control_chars = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t")
    if "\x00" in text or (text and control_chars / len(text) > 0.05):
        raise DocumentValidationError("O arquivo parece conter dados binarios, nao texto.")
    if not text.strip():
        raise DocumentValidationError("Arquivo vazio.")
    return text


def parse_document_bytes(
    source: str,
    data: bytes,
    *,
    max_bytes: int | None = None,
    max_pdf_pages: int | None = None,
    max_extracted_chars: int | None = None,
    trust_level: str = OFFICIAL_TRUST_LEVEL,
) -> list[dict[str, Any]]:
    """Valida conteudo e limites na memoria e retorna trechos; nao grava nada em disco."""
    byte_limit = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    page_limit = MAX_PDF_PAGES if max_pdf_pages is None else max_pdf_pages
    char_limit = MAX_EXTRACTED_CHARS if max_extracted_chars is None else max_extracted_chars
    safe_name = Path(source).name
    suffix = Path(safe_name).suffix.lower()
    if not safe_name or suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentValidationError("Extensao nao suportada. Use .md, .txt ou .pdf.")
    if not data:
        raise DocumentValidationError("Arquivo vazio.")
    if len(data) > byte_limit:
        limit_mb = byte_limit / (1024 * 1024)
        raise DocumentValidationError(f"Arquivo excede o limite de {limit_mb:g} MB.")

    if suffix == ".pdf":
        if b"%PDF-" not in data[:1024]:
            raise DocumentValidationError("Conteudo nao corresponde a um PDF valido.")
        chunks = _extract_pdf_chunks(
            io.BytesIO(data),
            safe_name,
            max_pages=page_limit,
            max_extracted_chars=char_limit,
        )
    else:
        text = _decode_text(data)
        chunks = (
            parse_markdown_sections(text, safe_name)
            if suffix == ".md"
            else parse_plain_text(text, safe_name)
        )

    if not chunks:
        raise DocumentValidationError(
            f"Nenhum texto util encontrado (minimo de {MIN_TEXT_CHARS} caracteres). "
            "Para PDF escaneado, aplique OCR antes do upload."
        )
    for chunk in chunks:
        chunk["trust_level"] = trust_level
    return chunks


def load_document_chunks(
    path: Path,
    trust_level: str = OFFICIAL_TRUST_LEVEL,
) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return []
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DocumentValidationError(f"Nao foi possivel ler o arquivo: {exc}") from exc
    return parse_document_bytes(path.name, data, trust_level=trust_level)


def save_uploaded_document(
    uploads_dir: Path,
    filename: str,
    data: bytes,
    *,
    reserved_dir: Path | None = None,
    audit_log_path: Path | None = None,
) -> Path:
    """Valida o upload antes de gravar em uploads_dir e recusa substituir arquivos existentes."""
    raw_name = filename if isinstance(filename, str) else str(filename or "")
    size_bytes = len(data) if isinstance(data, (bytes, bytearray)) else None

    def _audit(accepted: bool, reason: str | None = None) -> None:
        if audit_log_path is not None:
            write_upload_event(
                audit_log_path,
                filename=raw_name,
                accepted=accepted,
                reason=reason,
                size_bytes=size_bytes,
                trust_level=USER_UPLOAD_TRUST_LEVEL,
            )

    try:
        safe_name = Path(raw_name).name if raw_name else ""
        if not is_valid_upload_name(safe_name):
            _audit(False, "invalid_name")
            raise DocumentValidationError(
                "Nome de arquivo invalido. Use ate 121 caracteres entre letras, numeros, ponto, hifen e underscore, comecando por letra ou numero."
            )
        try:
            parse_document_bytes(safe_name, data, trust_level=USER_UPLOAD_TRUST_LEVEL)
        except DocumentValidationError:
            _audit(False, "validation_failed")
            raise

        uploads_dir = uploads_dir.resolve()
        target = (uploads_dir / safe_name).resolve()
        if target.parent != uploads_dir:
            _audit(False, "invalid_path")
            raise DocumentValidationError("Nome de arquivo invalido.")
        if reserved_dir is not None and (reserved_dir / safe_name).exists():
            _audit(False, "reserved_collision")
            raise DocumentValidationError(
                f"Ja existe um documento oficial chamado '{safe_name}'. Renomeie o arquivo para enviar."
            )
        uploads_dir.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            _audit(False, "already_exists")
            raise DocumentValidationError(
                f"Ja existe um arquivo chamado '{safe_name}'. Renomeie o arquivo para enviar."
            )
        try:
            with target.open("xb") as fh:
                fh.write(data)
        except FileExistsError as exc:
            _audit(False, "already_exists")
            raise DocumentValidationError(
                f"Ja existe um arquivo chamado '{safe_name}'. Renomeie o arquivo para enviar."
            ) from exc
        except OSError as exc:
            if target.exists() or target.is_symlink():
                target.unlink(missing_ok=True)
            _audit(False, f"os_error:{type(exc).__name__}")
            raise DocumentValidationError("Nao foi possivel salvar o arquivo enviado.") from exc
    except DocumentValidationError:
        raise
    except OSError as exc:
        _audit(False, f"os_error:{type(exc).__name__}")
        raise DocumentValidationError("Nao foi possivel salvar o arquivo enviado.") from exc
    _audit(True, None)
    return target


def list_uploaded_documents(uploads_dir: Path) -> list[dict[str, Any]]:
    """Lista arquivos enviados pelo usuario em uploads_dir (sem symlinks)."""
    if not uploads_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(uploads_dir.iterdir()):
        if not path.is_file() or path.is_symlink():
            continue
        if not is_valid_upload_name(path.name):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            size_bytes = path.stat().st_size
        except OSError:
            continue
        items.append({"name": path.name, "size_bytes": size_bytes})
    return items


def delete_uploaded_document(
    uploads_dir: Path,
    filename: str,
    *,
    reserved_dir: Path | None = None,
    audit_log_path: Path | None = None,
) -> None:
    """Remove exclusivamente um arquivo valido dentro de uploads_dir."""
    raw_name = filename if isinstance(filename, str) else str(filename or "")

    def _audit(deleted: bool, reason: str | None = None) -> None:
        if audit_log_path is not None:
            write_delete_event(
                audit_log_path,
                filename=raw_name,
                deleted=deleted,
                reason=reason,
                trust_level=USER_UPLOAD_TRUST_LEVEL,
            )

    try:
        if not is_valid_upload_name(raw_name):
            _audit(False, "invalid_name")
            raise DocumentValidationError("Nome de arquivo invalido para remocao.")
        if Path(raw_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            _audit(False, "unsupported_extension")
            raise DocumentValidationError("Tipo de arquivo nao permitido para remocao.")
        uploads_resolved = uploads_dir.resolve()
        if reserved_dir is not None:
            try:
                if uploads_resolved == reserved_dir.resolve():
                    _audit(False, "reserved_dir")
                    raise DocumentValidationError("Nao e permitido remover arquivos do diretorio oficial.")
            except OSError as exc:
                _audit(False, f"os_error:{type(exc).__name__}")
                raise DocumentValidationError("Nao foi possivel validar o diretorio de uploads.") from exc
        target = uploads_resolved / raw_name
        if target.is_symlink():
            _audit(False, "symlink_rejected")
            raise DocumentValidationError("Nao e permitido remover links simbolicos.")
        resolved_target = target.resolve()
        if resolved_target.parent != uploads_resolved:
            _audit(False, "invalid_path")
            raise DocumentValidationError("Nome de arquivo invalido para remocao.")
        if not resolved_target.exists() or not resolved_target.is_file():
            _audit(False, "file_not_found")
            raise DocumentValidationError("Arquivo nao encontrado em uploads.")
        target.unlink()
    except DocumentValidationError:
        raise
    except OSError as exc:
        _audit(False, f"os_error:{type(exc).__name__}")
        raise DocumentValidationError("Nao foi possivel remover o arquivo.") from exc
    _audit(True, None)


def _normalize_ollama_url(base_url: str) -> str:
    """Evita atraso de resolucao IPv6 de 'localhost' no Windows."""
    return base_url.rstrip("/").replace("://localhost:", "://127.0.0.1:")


def fetch_ollama_embedding(text: str, base_url: str, model: str, timeout_s: float = 30.0) -> list[float]:
    url = f"{_normalize_ollama_url(base_url)}/api/embeddings"
    response = httpx.post(url, json={"model": model, "prompt": text}, timeout=timeout_s)
    response.raise_for_status()
    data = response.json()
    return data["embedding"]


def fetch_ollama_embeddings_batch(
    texts: list[str],
    base_url: str,
    model: str,
    timeout_s: float = 60.0,
    batch_size: int = 32,
) -> list[list[float]]:
    """Gera embeddings em lote via /api/embed reutilizando a mesma conexao HTTP."""
    if not texts:
        return []
    clean_url = _normalize_ollama_url(base_url)
    embeddings: list[list[float]] = []
    with httpx.Client(timeout=timeout_s) as client:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = client.post(
                f"{clean_url}/api/embed",
                json={"model": model, "input": batch},
            )
            response.raise_for_status()
            data = response.json()
            batch_vecs = data.get("embeddings")
            if not isinstance(batch_vecs, list) or len(batch_vecs) != len(batch):
                raise ValueError("Resposta invalida de /api/embed")
            embeddings.extend(batch_vecs)
    return embeddings


def _list_document_files(directory: Path) -> list[Path]:
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def build_index(
    settings: Settings | None = None,
    *,
    vector_store: Any | None = None,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    chroma_store: Any | None = None
    if cfg.vector_backend == "chroma":
        from src.vector_store import ChromaVectorStore

        chroma_store = vector_store or ChromaVectorStore.from_settings(cfg)
        chroma_store.ensure_ready()

    docs_dir: Path = cfg.docs_dir
    if not docs_dir.exists():
        raise FileNotFoundError(f"Diretorio de documentos nao encontrado: {docs_dir}")

    uploads_dir: Path = cfg.uploads_dir
    sources: list[tuple[Path, str]] = [(docs_dir, OFFICIAL_TRUST_LEVEL)]
    if uploads_dir.exists():
        try:
            same_dir = uploads_dir.resolve() == docs_dir.resolve()
        except OSError:
            same_dir = False
        if not same_dir:
            sources.append((uploads_dir, USER_UPLOAD_TRUST_LEVEL))

    all_chunks: list[dict[str, Any]] = []
    indexed_files: list[str] = []
    skipped_files: list[dict[str, str]] = []
    indexed_by_trust = {OFFICIAL_TRUST_LEVEL: 0, USER_UPLOAD_TRUST_LEVEL: 0}
    total_doc_files = 0
    for directory, trust_level in sources:
        for path in _list_document_files(directory):
            total_doc_files += 1
            try:
                chunks = load_document_chunks(path, trust_level=trust_level)
            except (DocumentValidationError, OSError) as exc:
                skipped_files.append({"source": path.name, "reason": str(exc)})
                continue
            indexed_files.append(path.name)
            indexed_by_trust[trust_level] += 1
            all_chunks.extend(chunks)

    if total_doc_files and not indexed_files:
        details = "; ".join(f"{item['source']}: {item['reason']}" for item in skipped_files[:3])
        raise DocumentValidationError(
            f"Nenhum documento valido encontrado nos diretorios de documentos e uploads. {details}"
        )

    docs_tokens = [
        tokenize(f"{c['title']} {c['section']} {c['text']}") for c in all_chunks
    ]
    idf = compute_idf(docs_tokens)

    embedding_provider_used = cfg.embedding_provider
    dense_embeddings: list[list[float] | None] = [None] * len(all_chunks)
    if cfg.embedding_provider == "ollama" and all_chunks:
        texts = [f"{c['title']} - {c['section']}\n{c['text']}" for c in all_chunks]
        try:
            dense_embeddings = list(
                fetch_ollama_embeddings_batch(
                    texts,
                    cfg.ollama_base_url,
                    cfg.ollama_embed_model,
                    timeout_s=max(cfg.request_timeout_s, 60.0),
                )
            )
        except Exception:
            # Fallback automatico para TF-IDF se o Ollama nao estiver rodando ou falhar.
            embedding_provider_used = "tfidf"
            dense_embeddings = [None] * len(all_chunks)

    for chunk, tokens, dense_vec in zip(all_chunks, docs_tokens, dense_embeddings):
        chunk["tokens"] = tokens
        chunk["tfidf"] = tfidf_vector(tokens, idf)
        chunk["dense_embedding"] = dense_vec

    avg_dl = (sum(len(t) for t in docs_tokens) / len(docs_tokens)) if docs_tokens else 0.0
    index_data: dict[str, Any] = {
        "embedding_provider": embedding_provider_used,
        "doc_count": len(indexed_files),
        "chunk_count": len(all_chunks),
        "official_doc_count": indexed_by_trust[OFFICIAL_TRUST_LEVEL],
        "user_upload_doc_count": indexed_by_trust[USER_UPLOAD_TRUST_LEVEL],
        "avg_doc_len": avg_dl,
        "idf": idf,
        "chunks": all_chunks,
        "skipped_files": skipped_files,
    }

    if chroma_store is not None:
        chroma_store.upsert_chunks(all_chunks)
        keep_ids = {str(c["chunk_id"]) for c in all_chunks}
        chroma_store.delete_stale_ids(keep_ids)

    cfg.index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(index_data, ensure_ascii=False, indent=2)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=cfg.index_path.parent,
            prefix=".index-",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, cfg.index_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return {
        "embedding_provider": embedding_provider_used,
        "vector_backend": cfg.vector_backend,
        "doc_count": len(indexed_files),
        "chunk_count": len(all_chunks),
        "official_doc_count": indexed_by_trust[OFFICIAL_TRUST_LEVEL],
        "user_upload_doc_count": indexed_by_trust[USER_UPLOAD_TRUST_LEVEL],
        "index_path": str(cfg.index_path),
        "skipped_files": skipped_files,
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
