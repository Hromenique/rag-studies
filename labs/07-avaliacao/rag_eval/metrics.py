"""Métricas de recuperação e checagens determinísticas da resposta.

Tudo aqui é barato, rápido e reprodutível: rode a cada mudança. As métricas com
LLM (judge.py) são mais caras e ruidosas: rode quando estas não bastarem.
"""

from __future__ import annotations

import math
import re

# ---------------------------------------------------------------- recuperação
# ``relevant`` é uma lista de booleanos na ordem do ranking: o i-ésimo resultado é relevante?


def hit_at_k(relevant: list[bool], k: int) -> float:
    return float(any(relevant[:k]))


def reciprocal_rank(relevant: list[bool], k: int) -> float:
    return next((1 / pos for pos, rel in enumerate(relevant[:k], 1) if rel), 0.0)


def precision_at_k(relevant: list[bool], k: int) -> float:
    """Fração dos k resultados que é relevante: mede o RUÍDO enviado ao LLM."""
    return sum(relevant[:k]) / k


def ndcg_at_k(relevant: list[bool], k: int, n_relevant: int | None = None) -> float:
    """nDCG binário: premia relevantes no topo, com desconto logarítmico por posição.

    Diferente do MRR, conta TODOS os relevantes do top-k, não só o primeiro.
    ``n_relevant`` é quantos relevantes existem no total (para o ranking ideal).
    """
    dcg = sum(1 / math.log2(pos + 1) for pos, rel in enumerate(relevant[:k], 1) if rel)
    ideal_n = min(k, n_relevant if n_relevant is not None else sum(relevant))
    idcg = sum(1 / math.log2(pos + 1) for pos in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


# ---------------------------------------------------------------- resposta

_REFUSAL = re.compile(
    r"não (?:encontrei|encontr[ao]u?|há informaç|consta|contém|contêm|está (?:nos|presente)|é possível responder|tenho informaç)"
    r"|não (?:foi|é) mencionad|documentos não (?:tratam|abordam|mencionam|contêm|falam)",
    re.IGNORECASE,
)


def is_refusal(answer: str) -> bool:
    """A resposta diz que a informação não está nos documentos? (heurística por regex)"""
    return bool(_REFUSAL.search(answer))


def citation_precision(cited: list[int], relevant_by_rank: dict[int, bool]) -> float | None:
    """Das fontes citadas pelo modelo ([1], [3]...), quantas contêm o artigo esperado?

    ``None`` quando não há citação (métrica indefinida, não zero).
    """
    if not cited:
        return None
    return sum(relevant_by_rank.get(c, False) for c in cited) / len(cited)
