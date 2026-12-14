"""Indexação com LangChain: splitter → embeddings → Chroma."""

from __future__ import annotations

import bisect
import os
import re
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
_ARTICLE_RE = re.compile(r"(?m)^\s*Art\.\s*(\d+)[º°]?(-[A-Z])?")


def make_embeddings(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Embeddings locais via sentence-transformers, com os prefixos do E5.

    ``encode_kwargs`` vale para os documentos e ``query_encode_kwargs`` para a
    pergunta — é assim que o LangChain expressa a busca assimétrica do módulo 2.
    """
    is_e5 = "e5" in model_name.lower()
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True, "prompt": "passage: " if is_e5 else ""},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": "query: " if is_e5 else ""},
    )


def make_splitter(chunk_size: int = 1200, chunk_overlap: int = 200) -> RecursiveCharacterTextSplitter:
    """O splitter mais usado do LangChain.

    Tenta quebrar pelo separador mais "forte" primeiro (parágrafo), e só desce
    para linha, frase, palavra e caractere quando o pedaço ainda é grande demais.
    ``add_start_index`` grava no metadado onde o chunk começa no documento original.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
        add_start_index=True,
    )


def annotate_articles(doc: Document, chunks: list[Document]) -> None:
    """Grava em cada chunk os artigos que ele cobre (para citação e avaliação).

    Um chunk que começa no meio de um artigo pertence ao último "Art. N" que
    apareceu antes dele no documento — por isso usamos o ``start_index``.
    """
    text = doc.page_content
    headers = [(m.start(), m.group(1) + (m.group(2) or "")) for m in _ARTICLE_RE.finditer(text)]
    positions = [p for p, _ in headers]
    page_starts = doc.metadata.get("page_starts")
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        end = start + len(chunk.page_content)
        i = bisect.bisect_right(positions, start) - 1  # último artigo que começa antes do chunk
        ids = ([headers[i][1]] if i >= 0 else []) + [a for p, a in headers if start < p < end]
        ids = list(dict.fromkeys(ids))
        chunk.metadata["article_ids"] = ",".join(ids)
        if ids:
            label = f"Art. {ids[0]}" if len(ids) == 1 else f"Arts. {ids[0]} a {ids[-1]}"
            chunk.metadata["articles"] = label
        if page_starts:
            chunk.metadata["page"] = bisect.bisect_right(page_starts, start)  # 1-based
        chunk.metadata.pop("page_starts", None)  # Chroma só aceita metadados escalares


def split_documents(docs: list[Document], chunk_size: int = 1200, chunk_overlap: int = 200) -> list[Document]:
    splitter = make_splitter(chunk_size, chunk_overlap)
    chunks: list[Document] = []
    for doc in docs:
        doc_chunks = splitter.split_documents([doc])
        annotate_articles(doc, doc_chunks)
        for n, c in enumerate(doc_chunks):
            c.id = f"{doc.metadata['doc_id']}#{n}"
        chunks.extend(doc_chunks)
    return chunks


def build_vector_store(chunks: list[Document], persist_dir: Path, embeddings: HuggingFaceEmbeddings) -> Chroma:
    """Cria (do zero) uma coleção Chroma persistida em disco.

    ``space: cosine`` faz o Chroma usar distância de cosseno no índice HNSW
    (o padrão é L2; com vetores normalizados a ordenação seria a mesma, mas os
    scores ficam mais fáceis de ler).
    """
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    store = Chroma(
        collection_name="corpus",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    store.add_documents(chunks, ids=[c.id for c in chunks])
    return store


def open_vector_store(persist_dir: Path, embeddings: HuggingFaceEmbeddings) -> Chroma:
    if not persist_dir.exists():
        raise FileNotFoundError(f"Índice não encontrado em {persist_dir}. Rode: uv run rag03 index")
    return Chroma(collection_name="corpus", embedding_function=embeddings, persist_directory=str(persist_dir))
