"""Loaders: arquivo → ``Document`` do LangChain.

O ``langchain-community``, que reunia centenas de loaders prontos (``TextLoader``,
``PyPDFLoader``...), foi descontinuado em 2026. A recomendação do próprio LangChain
é usar pacotes de integração dedicados (``langchain-docling``, ``langchain-unstructured``…)
ou escrever o loader no código da aplicação. Para os nossos formatos, são poucas
linhas, e você controla exatamente o que vira metadado.

Um ``Document`` é só ``page_content: str`` + ``metadata: dict``.
"""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document


def _front_matter(raw: str) -> tuple[dict[str, str], str]:
    if not raw.startswith("---"):
        return {}, raw
    _, header, body = raw.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, body.lstrip()


def load_markdown_corpus(corpus_dir: Path) -> list[Document]:
    """Um ``Document`` por lei, a partir dos .md limpos de ``datasets/corpus``."""
    docs = []
    for path in sorted(corpus_dir.glob("*.md")):
        meta, body = _front_matter(path.read_text(encoding="utf-8"))
        docs.append(Document(page_content=body, metadata={**meta, "doc_id": path.stem, "format": "markdown"}))
    return docs


def load_pdf(path: Path, title: str = "", short_title: str = "", clean: bool = False) -> Document:
    """Um ``Document`` por PDF, com os offsets de início de cada página.

    Juntamos as páginas num documento só (em vez de um ``Document`` por página,
    como fazia o ``PyPDFLoader``) para que um artigo que atravessa a quebra de
    página não seja partido ao meio. Os offsets permitem saber depois em que
    página cada chunk começa — útil para citar "p. 7".

    ``clean=True`` aplica ``clean_pdf_text`` página a página (antes de calcular os
    offsets, para que continuem válidos).
    """
    from pypdf import PdfReader

    reader = PdfReader(path)
    parts, page_starts, offset = [], [], 0
    for page in reader.pages:
        text = page.extract_text() or ""
        if clean:
            text = clean_pdf_text(text)
        page_starts.append(offset)
        parts.append(text)
        offset += len(text) + 1  # +1 pelo "\n" do join
    return Document(
        page_content="\n".join(parts),
        metadata={
            "doc_id": path.stem,
            "title": title or path.stem,
            "short_title": short_title or path.stem,
            "source": str(path),
            "format": "pdf-limpo" if clean else "pdf",
            "page_starts": page_starts,  # lista: só para uso interno, não vai para o vector store
        },
    )


def load_pdf_corpus(raw_dir: Path, markdown_docs: list[Document], clean: bool = False) -> list[Document]:
    """Carrega os PDFs de ``datasets/raw`` reaproveitando títulos do corpus Markdown."""
    titles = {d.metadata["doc_id"]: d.metadata for d in markdown_docs}
    docs = []
    for path in sorted(raw_dir.glob("*.pdf")):
        meta = titles.get(path.stem, {})
        docs.append(load_pdf(path, meta.get("title", ""), meta.get("short_title", ""), clean=clean))
    if not docs:
        raise FileNotFoundError(
            f"Nenhum PDF em {raw_dir}. Rode: uv run python datasets/scripts/download_corpus.py --pdf"
        )
    return docs


_EDITORIAL_NOTE = re.compile(
    r"\((?=[^()]*(?:[Rr]edação dada|[Ii]ncluíd|[Aa]crescid|[Rr]evogad|[Vv]ide|[Vv]igência|convertida|republicad))"
    r"[^()]*(?:\([^()]*\)[^()]*)*\)"
)


def clean_pdf_text(text: str) -> str:
    """Limpeza mínima de texto extraído de PDF (módulo 3).

    - junta linhas quebradas no meio da frase (o PDF quebra por largura de coluna);
    - preserva quebras antes de marcadores estruturais (Art., §, incisos, alíneas, títulos);
    - colapsa espaços duplicados do texto justificado;
    - remove notas editoriais como "(Inciso com redação dada pela Lei nº ...)",
      que repetem dezenas de vezes e "puxam" os embeddings para o mesmo lugar.
    """
    structural = r"(?:Art\.\s|§\s|Parágrafo único|[IVXLC]+\s*-\s|[a-z]\)\s|CAPÍTULO|Seção|TÍTULO)"
    text = re.sub(r"[ \t]+", " ", text)
    text = _EDITORIAL_NOTE.sub("", text)
    # quebra de linha que NÃO precede um marcador estrutural vira espaço
    text = re.sub(rf"\n(?!{structural})", " ", text)
    # cada marcador estrutural começa um parágrafo
    text = re.sub(rf"\s*\n(?={structural})", "\n\n", text)
    return text.strip()
