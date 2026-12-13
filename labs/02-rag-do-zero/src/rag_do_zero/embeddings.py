"""Modelos de embedding.

``Embedder`` é um *Protocol* (equivalente a uma interface em Java/TypeScript):
qualquer classe com estes métodos serve. Isso permite trocar o modelo real por
um falso nos testes, sem baixar nada.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Retorna uma matriz (n, d) de vetores normalizados."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Retorna um vetor (d,) normalizado."""
        ...


class SentenceTransformerEmbedder:
    """Modelo local via ``sentence-transformers``.

    Os modelos da família E5 exigem prefixos: ``query:`` na pergunta e
    ``passage:`` nos documentos (ver módulo 2, seção 2.6). Para outros modelos,
    passe prefixos vazios ou os que o *model card* indicar.
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        query_prefix: str | None = None,
        doc_prefix: str | None = None,
        batch_size: int = 32,
    ) -> None:
        # import tardio: carregar torch é lento e desnecessário nos testes
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        is_e5 = "e5" in model_name.lower()
        self.query_prefix = query_prefix if query_prefix is not None else ("query: " if is_e5 else "")
        self.doc_prefix = doc_prefix if doc_prefix is not None else ("passage: " if is_e5 else "")
        self.batch_size = batch_size

    @property
    def max_seq_length(self) -> int:
        return int(self.model.max_seq_length)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            [self.doc_prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 64,
            convert_to_numpy=True,
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            self.query_prefix + text, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)


class HashingEmbedder:
    """Embedder determinístico e sem modelo, só para testes.

    Faz *feature hashing* das palavras: textos que compartilham palavras ficam
    próximos. É um "bag of words" — sem semântica nenhuma, mas suficiente para
    testar o encanamento do pipeline.
    """

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in text.lower().split():
            h = int(hashlib.md5(word.strip(".,;:?!()").encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)
