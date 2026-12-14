"""Fusão de rankings (RRF) e diversidade (MMR)."""

from __future__ import annotations

import numpy as np


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion (Cormack et al., 2009).

    Cada lista contribui 1 / (k + posição) para cada documento. Usa só as
    POSIÇÕES, não os scores: por isso combina rankings de escalas incompatíveis
    (BM25 vai de 0 a ~30, cosseno de 0 a 1) sem precisar normalizar nada.
    ``k=60`` é o valor do artigo original e funciona bem na prática.
    """
    score: dict[int, float] = {}
    for ranking in rankings:
        for pos, doc in enumerate(ranking, 1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + pos)
    return sorted(score, key=score.__getitem__, reverse=True)


def mmr(query: np.ndarray, candidates: np.ndarray, ids: list[int], k: int, lam: float = 0.7) -> list[int]:
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998).

    Escolhe, um a um, o candidato que maximiza
        λ × sim(pergunta, doc) − (1 − λ) × max sim(doc, já escolhidos)
    λ=1 é a busca normal; λ menor troca relevância por diversidade. Útil quando o
    top-k vem cheio de chunks quase repetidos (overlap, documentos duplicados).
    """
    relevance = candidates @ query
    chosen: list[int] = []
    remaining = list(range(len(ids)))
    while remaining and len(chosen) < k:
        if chosen:
            redundancy = (candidates[remaining] @ candidates[chosen].T).max(axis=1)
        else:
            redundancy = np.zeros(len(remaining))
        best = remaining[int(np.argmax(lam * relevance[remaining] - (1 - lam) * redundancy))]
        chosen.append(best)
        remaining.remove(best)
    return [ids[i] for i in chosen]
