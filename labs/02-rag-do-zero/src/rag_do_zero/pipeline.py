"""O RAG completo: indexação (offline) + consulta (online)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .documents import chunk_corpus, load_corpus
from .embeddings import Embedder
from .index import SearchResult, VectorIndex
from .llm import LLM, LLMResponse
from .prompt import SYSTEM_PROMPT, build_user_message


@dataclass
class Answer:
    question: str
    text: str
    sources: list[SearchResult]
    cited_ids: list[int]
    llm: LLMResponse
    timings: dict[str, float] = field(default_factory=dict)


def build_index(corpus_dir: Path, embedder: Embedder, max_chars: int = 1200, overlap: int = 1) -> VectorIndex:
    """Pipeline de indexação: carregar → dividir → embeddar → armazenar."""
    docs = load_corpus(corpus_dir)
    chunks = chunk_corpus(docs, max_chars=max_chars, overlap_paragraphs=overlap)
    vectors = embedder.embed_documents([c.text for c in chunks])
    index = VectorIndex(embedding_model=embedder.name)
    index.add(chunks, vectors)
    return index


class RAG:
    def __init__(self, index: VectorIndex, embedder: Embedder, llm: LLM, k: int = 5) -> None:
        if index.embedding_model != embedder.name:
            # a regra de ouro do módulo 1: o mesmo modelo dos dois lados
            raise ValueError(
                f"Índice criado com '{index.embedding_model}', mas a consulta usa '{embedder.name}'. "
                "Reindexe o corpus com o mesmo modelo."
            )
        self.index, self.embedder, self.llm, self.k = index, embedder, llm, k

    def retrieve(self, question: str, k: int | None = None) -> list[SearchResult]:
        return self.index.search(self.embedder.embed_query(question), k or self.k)

    def ask(self, question: str, k: int | None = None) -> Answer:
        t0 = time.perf_counter()
        results = self.retrieve(question, k)
        t1 = time.perf_counter()
        response = self.llm.generate(SYSTEM_PROMPT, build_user_message(question, results))
        t2 = time.perf_counter()
        valid_ids = {r.rank for r in results}
        # aceita "[2]" e também "[2, 5]" (modelos menores costumam agrupar citações)
        groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", response.text)
        cited = sorted({int(n) for g in groups for n in g.split(",")} & valid_ids)
        return Answer(
            question=question,
            text=response.text,
            sources=results,
            cited_ids=cited,
            llm=response,
            timings={"retrieval_s": t1 - t0, "generation_s": t2 - t1},
        )
