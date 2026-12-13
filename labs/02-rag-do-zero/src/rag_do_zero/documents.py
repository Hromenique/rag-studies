"""Carregamento do corpus e divisão em chunks.

O corpus fica em ``datasets/corpus/*.md``: um arquivo Markdown por lei, com um
cabeçalho YAML simples (título, fonte) e o texto da lei. Aqui fazemos o chunking
mais simples que ainda é razoável: juntar parágrafos até um limite de
caracteres, com sobreposição de um parágrafo entre chunks vizinhos.

O módulo 4 do material discute estratégias melhores; o lab 04 as compara.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# "Art. 5º", "Art. 10.", "Art. 18-A" ...
_ARTICLE_RE = re.compile(r"^Art\.\s*(\d+[º°]?(?:-[A-Z])?)", re.IGNORECASE)


@dataclass
class Document:
    """Um documento de origem (aqui: uma lei inteira)."""

    doc_id: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class Chunk:
    """Um pedaço de documento: a unidade que é embeddada, recuperada e citada."""

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def source(self) -> str:
        """Rótulo legível da origem, usado nas citações (ex.: 'LGPD, Art. 7º')."""
        title = self.metadata.get("short_title") or self.metadata.get("title", self.doc_id)
        articles = self.metadata.get("articles")
        return f"{title}, {articles}" if articles else title


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Lê um cabeçalho ``---``/``---`` com linhas ``chave: valor`` (sem depender de PyYAML)."""
    if not raw.startswith("---"):
        return {}, raw
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, body.lstrip()


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Carrega todos os ``.md`` do diretório como documentos."""
    docs = []
    for path in sorted(corpus_dir.glob("*.md")):
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        docs.append(Document(doc_id=path.stem, title=meta.get("title", path.stem), text=body, metadata=meta))
    if not docs:
        raise FileNotFoundError(
            f"Nenhum .md em {corpus_dir}. Rode antes: uv run python datasets/scripts/download_corpus.py"
        )
    return docs


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Quebra um parágrafo maior que ``max_chars`` em frases (último recurso: corte bruto)."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.;:])\s+", paragraph):
        while len(sentence) > max_chars:  # frase gigante: corte bruto
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _article_label(articles: list[str]) -> str:
    unique = list(dict.fromkeys(articles))
    if not unique:
        return ""
    if len(unique) == 1:
        return f"Art. {unique[0]}"
    return f"Arts. {unique[0]} a {unique[-1]}"


def chunk_document(doc: Document, max_chars: int = 1200, overlap_paragraphs: int = 1) -> list[Chunk]:
    """Agrupa parágrafos consecutivos em chunks de até ``max_chars`` caracteres.

    - Parágrafos nunca são cortados ao meio (exceto os maiores que ``max_chars``).
    - Os últimos ``overlap_paragraphs`` parágrafos de um chunk repetem no início do
      próximo, para que uma informação na fronteira não se perca.
    - Cada chunk guarda quais artigos cobre, para citação.
    """
    paragraphs: list[tuple[str, str | None]] = []  # (texto, artigo vigente)
    current_article: str | None = None
    for para in _paragraphs(doc.text):
        match = _ARTICLE_RE.match(para)
        if match:
            current_article = match.group(1)
        for piece in _split_long(para, max_chars):
            paragraphs.append((piece, current_article))

    chunks: list[Chunk] = []
    window: list[tuple[str, str | None]] = []

    def flush() -> None:
        text = "\n\n".join(p for p, _ in window)
        articles = [a for _, a in window if a]
        ids = dict.fromkeys(re.sub(r"[º°]", "", a) for a in articles)  # "18", "55-K"... sem repetir
        meta = {
            **doc.metadata,
            "title": doc.title,
            "articles": _article_label(articles),  # rótulo para citação: "Arts. 5º a 7º"
            "article_ids": ",".join(ids),  # lista para filtros/avaliação: "5,6,7"
        }
        chunks.append(Chunk(f"{doc.doc_id}#{len(chunks)}", doc.doc_id, text, meta))

    def joined_len(items: list[tuple[str, str | None]]) -> int:
        return sum(len(p) for p, _ in items) + 2 * max(len(items) - 1, 0)  # "\n\n" entre parágrafos

    for para, article in paragraphs:
        if window and joined_len([*window, (para, article)]) > max_chars:
            flush()
            window = window[-overlap_paragraphs:] if overlap_paragraphs else []
            # se a sobreposição + o novo parágrafo ainda estouram, descarta a sobreposição
            if joined_len([*window, (para, article)]) > max_chars:
                window = []
        window.append((para, article))
    if window:
        flush()
    return chunks


def chunk_corpus(docs: list[Document], max_chars: int = 1200, overlap_paragraphs: int = 1) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_chars, overlap_paragraphs)]
