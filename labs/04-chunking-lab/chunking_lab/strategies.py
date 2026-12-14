"""Estratégias de chunking comparadas no lab 04 (módulo 4).

Toda estratégia recebe o texto de uma lei e devolve ``Chunk``s com:

- ``embed_text``: o que vira vetor (pode incluir um cabeçalho de contexto);
- ``llm_text``: o que é enviado ao LLM se o chunk for recuperado
  (no parent-child, o artigo inteiro);
- ``article_ids``: artigos cobertos, para a avaliação.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

ARTICLE_RE = re.compile(r"(?m)^Art\.\s*(\d+)[º°]?(-[A-Z])?\.?")
HEADING_RE = re.compile(r"^(CAPÍTULO|Seção|TÍTULO)\b")


@dataclass
class Chunk:
    doc_id: str
    embed_text: str
    llm_text: str
    article_ids: list[str]
    parent_id: str | None = None  # parent-child: chunks com o mesmo pai viram 1 resultado


@dataclass
class Law:
    doc_id: str
    short_title: str
    text: str


# ---------------------------------------------------------------- utilidades


def articles_in_span(text: str, start: int, end: int) -> list[str]:
    """Artigos cobertos por text[start:end]: o vigente no início + os que começam dentro."""
    headers = [(m.start(), m.group(1) + (m.group(2) or "")) for m in ARTICLE_RE.finditer(text)]
    positions = [p for p, _ in headers]
    i = bisect.bisect_right(positions, start) - 1
    ids = ([headers[i][1]] if i >= 0 else []) + [a for p, a in headers if start < p < end]
    return list(dict.fromkeys(ids))


def spans_from_pieces(text: str, pieces: list[str]) -> list[tuple[int, int]]:
    """Localiza cada pedaço no texto original (os splitters não devolvem offsets)."""
    spans, cursor = [], 0
    for piece in pieces:
        start = text.find(piece[:50], max(0, cursor - len(piece)))
        start = start if start >= 0 else cursor
        spans.append((start, start + len(piece)))
        cursor = start + 1
    return spans


@dataclass
class ArticleUnit:
    """Um artigo com o seu contexto hierárquico (capítulo, seção)."""

    article_id: str
    text: str
    path: str  # "LGPD › CAPÍTULO III — DOS DIREITOS DO TITULAR › Art. 18"
    caput: str  # primeira frase do artigo


def first_sentence(paragraph: str, max_chars: int = 240) -> str:
    """Primeira frase de um artigo, sem cortar no "Art." do início nem em "art. 4º" no meio."""
    head = ARTICLE_RE.match(paragraph)
    offset = head.end() if head else 0
    rest = re.split(r"(?<=[:.;])\s+(?=[A-Z§])", paragraph[offset:], maxsplit=1)[0]
    sentence = paragraph[:offset] + rest
    return sentence if len(sentence) <= max_chars else sentence[:max_chars].rsplit(" ", 1)[0] + "…"


def parse_articles(law: Law) -> list[ArticleUnit]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", law.text) if p.strip()]
    units: list[ArticleUnit] = []
    chapter = section = ""
    current: list[str] = []
    current_id = None

    def close() -> None:
        if current_id is not None:
            body = "\n\n".join(current)
            caput = first_sentence(current[0])
            path = " › ".join(x for x in [law.short_title, chapter, section, f"Art. {current_id}"] if x)
            units.append(ArticleUnit(current_id, body, path, caput))

    i = 0
    while i < len(paragraphs):
        para = paragraphs[i]
        heading = HEADING_RE.match(para)
        if heading:
            # o título do capítulo/seção vem no parágrafo seguinte, em geral
            title = paragraphs[i + 1] if i + 1 < len(paragraphs) and not ARTICLE_RE.match(paragraphs[i + 1]) else ""
            label = f"{para} — {title}" if title else para
            if heading.group(1) in ("CAPÍTULO", "TÍTULO"):
                chapter, section = label, ""
            else:
                section = label
            i += 2 if title else 1
            continue
        m = ARTICLE_RE.match(para)
        if m:
            close()
            current_id, current = m.group(1) + (m.group(2) or ""), [para]
        elif current_id is not None:
            current.append(para)
        i += 1
    close()
    return units


def pack_paragraphs(paragraphs: list[str], max_chars: int) -> list[str]:
    """Agrupa parágrafos consecutivos até max_chars (sem sobreposição)."""
    out, window = [], []
    for p in paragraphs:
        if window and len("\n\n".join([*window, p])) > max_chars:
            out.append("\n\n".join(window))
            window = []
        window.append(p)
    if window:
        out.append("\n\n".join(window))
    return out


# ---------------------------------------------------------------- estratégias


def fixed_size(law: Law, size: int, overlap: int) -> list[Chunk]:
    """Janela fixa de caracteres, sem respeitar nada (nem palavras)."""
    step = size - overlap
    chunks = []
    for start in range(0, len(law.text), step):
        piece = law.text[start : start + size]
        chunks.append(Chunk(law.doc_id, piece, piece, articles_in_span(law.text, start, start + len(piece))))
    return chunks


def recursive(law: Law, size: int, overlap: int) -> list[Chunk]:
    """RecursiveCharacterTextSplitter do LangChain: parágrafo → linha → frase → palavra."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                              separators=["\n\n", "\n", ". ", "; ", " ", ""])
    pieces = splitter.split_text(law.text)
    return [
        Chunk(law.doc_id, p, p, articles_in_span(law.text, s, e))
        for p, (s, e) in zip(pieces, spans_from_pieces(law.text, pieces))
    ]


def by_article(law: Law, max_chars: int, with_context: bool) -> list[Chunk]:
    """Um chunk por artigo; artigos longos viram vários chunks por parágrafos.

    Com ``with_context``, cada chunk ganha um cabeçalho com a hierarquia
    (lei › capítulo › seção › artigo) e, nos pedaços de continuação, o caput do
    artigo — o "cabeçalho de contexto" que devolve ao pedaço o sentido que ele
    perdeu ao ser separado.
    """
    chunks = []
    for unit in parse_articles(law):
        parts = pack_paragraphs(unit.text.split("\n\n"), max_chars)
        for n, part in enumerate(parts):
            if with_context:
                header = unit.path if n == 0 else f"{unit.path} (continuação) — {unit.caput}"
                text = f"[{header}]\n{part}"
            else:
                text = part
            chunks.append(Chunk(law.doc_id, text, text, [unit.article_id]))
    return chunks


def parent_child(law: Law, child_chars: int, parent_max_chars: int) -> list[Chunk]:
    """Busca em pedaços pequenos (filhos), entrega o artigo inteiro (pai).

    Os filhos levam o cabeçalho de contexto; artigos maiores que
    ``parent_max_chars`` são entregues em partes (o "pai" é a parte).
    """
    chunks = []
    for unit in parse_articles(law):
        for pn, parent in enumerate(pack_paragraphs(unit.text.split("\n\n"), parent_max_chars)):
            parent_id = f"{law.doc_id}:{unit.article_id}:{pn}"
            parent_text = f"[{unit.path}]\n{parent}"
            for child in pack_paragraphs(parent.split("\n\n"), child_chars):
                embed = f"[{unit.path} — {unit.caput}]\n{child}"
                chunks.append(Chunk(law.doc_id, embed, parent_text, [unit.article_id], parent_id))
    return chunks


def semantic(law: Law, embed: Callable[[list[str]], np.ndarray], percentile: float, max_chars: int) -> list[Chunk]:
    """Chunking semântico: corta onde o assunto muda.

    Embedda cada parágrafo, mede a distância entre vizinhos e corta nos saltos
    acima do percentil escolhido (e sempre que passar de ``max_chars``).
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", law.text) if p.strip()]
    vectors = embed(paragraphs)
    distances = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = np.percentile(distances, percentile)
    pieces, window = [], [paragraphs[0]]
    for para, dist in zip(paragraphs[1:], distances):
        if dist > threshold or len("\n\n".join([*window, para])) > max_chars:
            pieces.append("\n\n".join(window))
            window = []
        window.append(para)
    pieces.append("\n\n".join(window))
    return [
        Chunk(law.doc_id, p, p, articles_in_span(law.text, s, e))
        for p, (s, e) in zip(pieces, spans_from_pieces(law.text, pieces))
    ]
