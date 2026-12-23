"""Recuperação: busca densa com pré-filtro de acesso + reranking com cross-encoder.

A combinação vem do lab 06, onde denso + rerank foi a melhor técnica no golden
set (MRR 0,69 → 0,79). O filtro de acesso vai **dentro** da busca (``where``),
antes do top-k: um documento que o usuário não pode ver nunca chega ao prompt.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Hit:
    id: str
    text: str
    meta: dict
    score: float  # do reranker se houver, senão 1 - distância de cosseno

    @property
    def source(self) -> str:
        return self.meta["source"]


def access_filter(groups: list[str], quarantine: bool = True) -> dict | None:
    """Filtro do Chroma: só chunks de grupos do usuário e, opcionalmente, fora da quarentena."""
    clauses: list[dict] = [{"acl": {"$in": groups}}]
    if quarantine:
        clauses.append({"suspeito": False})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class Retriever:
    def __init__(self, collection, embedder, reranker=None, candidates: int = 20, k: int = 4) -> None:
        self.collection = collection
        self.embedder = embedder
        self.reranker = reranker  # CrossEncoder (sentence-transformers) ou None
        self.candidates = candidates
        self.k = k

    def dense(self, question: str, n: int, where: dict | None) -> list[Hit]:
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(question).tolist()],
            n_results=n,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(i, t, m, 1 - d)
            for i, t, m, d in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0],
                                  strict=True)
        ]

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        if self.reranker is None or not hits:
            return hits
        scores = self.reranker.predict([(question, h.text) for h in hits])
        for h, s in zip(hits, scores, strict=True):
            h.score = float(s)
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def search(self, question: str, groups: list[str], quarantine: bool = True, k: int | None = None,
               tracer=None) -> list[Hit]:
        from .tracing import NullTracer

        tracer = tracer or NullTracer()
        where = access_filter(groups, quarantine)
        with tracer.span("buscar", candidatos=self.candidates) as s:
            hits = self.dense(question, self.candidates, where)
            s["encontrados"] = len(hits)
        with tracer.span("reranquear", ativo=self.reranker is not None):
            hits = self.rerank(question, hits)
        return hits[: k or self.k]
