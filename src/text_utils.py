from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

STOPWORDS_PT_EN = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "sob", "sobre",
    "e", "ou", "mas", "se", "que", "qual", "quais", "como", "quando", "onde", "porque",
    "porquê", "é", "são", "foi", "ser", "ter", "tem", "deve", "devem", "pode", "podem",
    "ao", "aos", "à", "às", "pelo", "pela", "pelos", "pelas", "esse", "essa", "isso",
    "este", "esta", "isto", "seu", "sua", "seus", "suas", "mais", "menos", "muito",
    "já", "ainda", "também", "apenas", "somente", "cada", "todo", "toda", "todos",
    "todas", "qualquer", "the", "is", "are", "of", "to", "in", "for", "and", "or",
    "what", "which", "how", "when", "where", "should", "must", "can", "from", "with",
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    # Remove acentos e caracteres de controle de formato (categoria Cf, como
    # zero-width space, marcas bidi e soft hyphen) usados para ofuscar padroes.
    return "".join(
        ch
        for ch in decomposed
        if not unicodedata.combining(ch) and unicodedata.category(ch) != "Cf"
    )


def _light_stem_pt(token: str) -> str:
    """Normalizacao leve de plural/genero em portugues para melhorar recall lexical."""
    if len(token) <= 4 or any(ch.isdigit() for ch in token):
        return token
    if token.endswith("oes") or token.endswith("aes"):
        return token[:-3] + "ao"
    if token.endswith("eis") and len(token) > 5:
        return token[:-3] + "el"
    if token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) > 5 and token[-1] in ("a", "o"):
        token = token[:-1]
    return token


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    norm = normalize_text(text)
    raw = TOKEN_RE.findall(norm)
    tokens: list[str] = []
    for tok in raw:
        if remove_stopwords and tok in STOPWORDS_PT_EN:
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        tokens.append(_light_stem_pt(tok))
    return tokens


def compute_tf(tokens: list[str]) -> dict[str, float]:
    if not tokens:
        return {}
    counts = Counter(tokens)
    total = len(tokens)
    return {term: count / total for term, count in counts.items()}


def compute_idf(docs_tokens: list[list[str]]) -> dict[str, float]:
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return {}
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        for term in set(tokens):
            df[term] += 1
    return {term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}


def tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    tf = compute_tf(tokens)
    vec = {term: weight * idf.get(term, 1.0) for term, weight in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0.0:
        return {}
    return {term: v / norm for term, v in vec.items()}


def sparse_cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(term, 0.0) for term, val in vec_a.items())


def dense_cosine(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
