"""Cache semântico: reaproveita a resposta de uma pergunta *parecida* já respondida.

Três cuidados que o projeto mede ou testa:

1. **Limiar**: alto demais, quase nunca acerta; baixo demais, devolve a resposta
   de outra pergunta ("prazo da LAI" × "prazo da LGPD"). ``run.py cache`` mede.
2. **Escopo de acesso**: a chave inclui os grupos do usuário. Sem isso, uma
   resposta gerada com documentos internos vaza para quem não pode vê-los.
3. **Versão do índice**: quando a ingestão muda o corpus, as respostas antigas
   podem estar desatualizadas; a versão entra na chave e invalida tudo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CacheEntry:
    question: str
    vector: np.ndarray
    answer: object
    scope: str


class SemanticCache:
    def __init__(self, embedder, threshold: float = 0.99, scoped: bool = True) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.scoped = scoped  # False só para demonstrar o vazamento (run.py acl)
        self.entries: list[CacheEntry] = []

    def scope(self, groups: list[str], index_version: str) -> str:
        return f"{','.join(sorted(groups))}|{index_version}" if self.scoped else index_version

    def lookup(self, question: str, groups: list[str], index_version: str) -> tuple[object, float] | None:
        scope = self.scope(groups, index_version)
        candidates = [e for e in self.entries if e.scope == scope]
        if not candidates:
            return None
        q = self.embedder.embed_query(question)
        sims = np.array([float(e.vector @ q) for e in candidates])
        best = int(sims.argmax())
        return (candidates[best].answer, float(sims[best])) if sims[best] >= self.threshold else None

    def store(self, question: str, answer: object, groups: list[str], index_version: str) -> None:
        self.entries.append(CacheEntry(question, self.embedder.embed_query(question), answer,
                                       self.scope(groups, index_version)))
