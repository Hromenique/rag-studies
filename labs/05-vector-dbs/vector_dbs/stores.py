"""O mesmo corpus em três bancos vetoriais, atrás de uma interface mínima.

Cada adaptador faz duas coisas: ``upsert`` (grava chunks + vetores + metadados) e
``search`` (top-k por cosseno, com filtro opcional por documento). Comparar os três
lado a lado mostra que o conceito é o mesmo; mudam a API, onde o filtro é aplicado
e o que cada um oferece além disso.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

PG_DSN = os.environ.get("PG_DSN", "postgresql://rag:rag@localhost:5432/rag")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    source: str
    score: float  # similaridade de cosseno (maior = mais parecido)


@dataclass
class Record:
    chunk_id: str
    doc_id: str
    source: str
    text: str


class VectorStore(Protocol):
    name: str

    def upsert(self, records: list[Record], vectors: np.ndarray) -> None: ...

    def search(self, vector: np.ndarray, k: int, doc_id: str | None = None) -> list[Hit]: ...


# --------------------------------------------------------------------------- Chroma


class ChromaStore:
    """Chroma embutido: roda dentro do processo Python, persiste em uma pasta (como o SQLite)."""

    name = "Chroma"

    def __init__(self, path: Path, collection: str = "corpus") -> None:
        import chromadb

        self.client = chromadb.PersistentClient(path=str(path))
        self.collection_name = collection

    def upsert(self, records: list[Record], vectors: np.ndarray) -> None:
        if self.collection_name in [c.name for c in self.client.list_collections()]:
            self.client.delete_collection(self.collection_name)
        self.col = self.client.create_collection(
            self.collection_name, configuration={"hnsw": {"space": "cosine"}}
        )
        self.col.add(
            ids=[r.chunk_id for r in records],
            embeddings=vectors,
            documents=[r.text for r in records],
            metadatas=[{"doc_id": r.doc_id, "source": r.source} for r in records],
        )

    def search(self, vector: np.ndarray, k: int, doc_id: str | None = None) -> list[Hit]:
        col = self.client.get_collection(self.collection_name)
        res = col.query(
            query_embeddings=[vector],
            n_results=k,
            where={"doc_id": doc_id} if doc_id else None,  # filtro de metadados
            include=["metadatas", "distances"],
        )
        return [
            Hit(cid, m["doc_id"], m["source"], 1 - d)  # Chroma devolve distância de cosseno
            for cid, m, d in zip(res["ids"][0], res["metadatas"][0], res["distances"][0])
        ]


# --------------------------------------------------------------------------- pgvector


class PgVectorStore:
    """PostgreSQL + extensão pgvector: vetores são só mais uma coluna, ao lado do resto dos dados."""

    name = "pgvector"

    def __init__(self, dsn: str = PG_DSN, table: str = "chunks") -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)  # ensina o driver a converter numpy ↔ vector
        self.table = table

    def upsert(self, records: list[Record], vectors: np.ndarray) -> None:
        dim = vectors.shape[1]
        self.conn.execute(f"DROP TABLE IF EXISTS {self.table}")
        self.conn.execute(f"""
            CREATE TABLE {self.table} (
                chunk_id  text PRIMARY KEY,
                doc_id    text NOT NULL,
                source    text NOT NULL,
                content   text NOT NULL,
                embedding vector({dim}) NOT NULL
            )""")
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} VALUES (%s, %s, %s, %s, %s)",
                [(r.chunk_id, r.doc_id, r.source, r.text, v) for r, v in zip(records, vectors)],
            )
        # Índice HNSW com operador de cosseno. Criar o índice DEPOIS da carga é bem mais rápido.
        self.conn.execute(
            f"CREATE INDEX ON {self.table} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
        )
        self.conn.execute(f"CREATE INDEX ON {self.table} (doc_id)")
        self.conn.execute(f"ANALYZE {self.table}")

    def search(self, vector: np.ndarray, k: int, doc_id: str | None = None) -> list[Hit]:
        # <=> é a distância de cosseno; ORDER BY ... LIMIT é o que aciona o índice HNSW
        where = "WHERE doc_id = %(doc)s" if doc_id else ""
        rows = self.conn.execute(
            f"""SELECT chunk_id, doc_id, source, 1 - (embedding <=> %(q)s) AS score
                FROM {self.table} {where}
                ORDER BY embedding <=> %(q)s
                LIMIT %(k)s""",
            {"q": vector, "doc": doc_id, "k": k},
        ).fetchall()
        return [Hit(*row) for row in rows]


# --------------------------------------------------------------------------- Qdrant


class QdrantStore:
    """Qdrant: servidor dedicado a vetores, com filtros aplicados durante a busca no grafo."""

    name = "Qdrant"

    def __init__(self, url: str = QDRANT_URL, collection: str = "corpus") -> None:
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=url)
        self.collection = collection

    def upsert(self, records: list[Record], vectors: np.ndarray) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        )
        # índice de payload: torna o filtro por doc_id eficiente
        self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)
        self.client.upsert(
            self.collection,
            points=[
                # Qdrant exige id inteiro ou UUID; o id legível vai no payload
                models.PointStruct(id=i, vector=v.tolist(),
                                   payload={"chunk_id": r.chunk_id, "doc_id": r.doc_id, "source": r.source, "text": r.text})
                for i, (r, v) in enumerate(zip(records, vectors))
            ],
        )

    def search(self, vector: np.ndarray, k: int, doc_id: str | None = None) -> list[Hit]:
        from qdrant_client import models

        flt = (
            models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
            if doc_id else None
        )
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k, query_filter=flt)
        return [Hit(p.payload["chunk_id"], p.payload["doc_id"], p.payload["source"], p.score) for p in res.points]


# --------------------------------------------------------------------------- referência


class ExactStore:
    """Busca exata em numpy (a do lab 02): o gabarito para conferir os outros."""

    name = "numpy (exato)"

    def upsert(self, records: list[Record], vectors: np.ndarray) -> None:
        self.records, self.vectors = records, vectors

    def search(self, vector: np.ndarray, k: int, doc_id: str | None = None) -> list[Hit]:
        scores = self.vectors @ vector
        order = [i for i in np.argsort(-scores) if doc_id is None or self.records[i].doc_id == doc_id][:k]
        return [Hit(self.records[i].chunk_id, self.records[i].doc_id, self.records[i].source, float(scores[i]))
                for i in order]
