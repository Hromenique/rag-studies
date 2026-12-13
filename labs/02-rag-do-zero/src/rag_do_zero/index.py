"""Um "banco vetorial" de 60 linhas: matriz numpy + busca exata por produto escalar.

Com vetores normalizados, produto escalar == similaridade de cosseno (módulo 2).
Busca exata é O(n·d) por consulta — ótima até dezenas de milhares de chunks.
Os bancos do módulo 5 trocam exatidão por velocidade com índices aproximados (ANN).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .documents import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    rank: int


class VectorIndex:
    def __init__(self, embedding_model: str) -> None:
        self.embedding_model = embedding_model
        self.vectors: np.ndarray | None = None  # (n, d)
        self.chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("quantidade de chunks e de vetores difere")
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[SearchResult]:
        if self.vectors is None:
            raise RuntimeError("índice vazio — indexe o corpus primeiro")
        scores = self.vectors @ query_vector  # (n,) — cosseno com todos os chunks
        k = min(k, len(scores))
        # argpartition encontra os k maiores em O(n); depois ordenamos só esses k
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [SearchResult(self.chunks[i], float(scores[i]), rank) for rank, i in enumerate(top, 1)]

    # --- persistência: vetores em .npy, chunks em .jsonl, metadados em .json ---

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in self.chunks)
        meta = {"embedding_model": self.embedding_model, "n": len(self), "dim": int(self.vectors.shape[1])}
        (directory / "index.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: Path) -> VectorIndex:
        meta = json.loads((directory / "index.json").read_text())
        index = cls(meta["embedding_model"])
        index.vectors = np.load(directory / "vectors.npy")
        with open(directory / "chunks.jsonl", encoding="utf-8") as f:
            index.chunks = [Chunk(**json.loads(line)) for line in f]
        return index
