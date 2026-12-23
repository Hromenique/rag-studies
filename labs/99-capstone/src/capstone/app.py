"""Monta as peças reais (modelos, índice, LLM). Testes usam peças falsas no lugar."""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]  # labs/99-capstone
ROOT = HERE.parents[1]
SOURCES = [ROOT / "datasets" / "corpus", HERE / "data" / "internos", HERE / "data" / "terceiros"]
CHROMA_DIR = HERE / ".chroma"
TRACES = HERE / "outputs" / "traces.jsonl"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # o reranker multilíngue do lab 06

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # modelos já baixados nos labs anteriores


def make_embedder():
    from rag_do_zero.embeddings import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(EMBEDDING_MODEL)


def make_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL)


def make_service(embedder=None, with_cache: bool = True, ingest: bool = True):
    from rag_do_zero.llm import make_llm

    from .cache import SemanticCache
    from .ingest import load_sources, open_collection, sync
    from .pipeline import RagService, index_version
    from .retrieval import Retriever

    embedder = embedder or make_embedder()
    collection = open_collection(CHROMA_DIR)
    if ingest:
        report = sync(collection, embedder, load_sources(SOURCES))
        if report.embedded or report.removed:
            print(f"ingestão: {report}")
    retriever = Retriever(collection, embedder, make_reranker())
    cache = SemanticCache(embedder) if with_cache else None
    return RagService(retriever, make_llm(), cache, TRACES, index_version(collection))
