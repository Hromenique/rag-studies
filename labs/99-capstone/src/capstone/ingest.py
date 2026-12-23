"""Ingestão incremental: só embedda o que mudou, remove o que sumiu.

A ideia central é o **id por conteúdo**: o id do chunk é um hash do documento +
texto. Se um artigo muda, só os chunks daquele trecho ganham ids novos; os
outros continuam com o mesmo id e não são re-embeddados.

O erro comum é usar o id por posição (``lgpd#17``): inserir um parágrafo no
começo da lei desloca todos os chunks seguintes, e a "atualização incremental"
re-embedda quase tudo. ``run.py ingest`` mede as duas abordagens.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rag_do_zero.documents import Chunk, Document, chunk_document, load_corpus

from .security import scan_injection

IdScheme = Literal["conteudo", "posicao"]


@dataclass
class SyncReport:
    added: int = 0
    updated: int = 0  # mesmo id, conteúdo diferente (só acontece com ids por posição)
    removed: int = 0
    unchanged: int = 0
    embedded: int = 0  # quantos textos passaram pelo modelo de embedding
    seconds: float = 0.0
    quarantined: list[str] = field(default_factory=list)  # chunks com suspeita de injeção

    def __str__(self) -> str:
        return (f"{self.added} novos, {self.updated} alterados, {self.removed} removidos, {self.unchanged} inalterados; "
                f"{self.embedded} embeddados em {self.seconds:.1f} s; "
                f"{len(self.quarantined)} em quarentena")


def load_sources(dirs: list[Path]) -> list[Document]:
    """Carrega os ``.md`` de vários diretórios; ``acl`` vem do cabeçalho (padrão: público)."""
    docs = [d for directory in dirs for d in load_corpus(directory)]
    for d in docs:
        d.metadata.setdefault("acl", "publico")
    return docs


def chunk_id(chunk: Chunk, index: int, scheme: IdScheme) -> str:
    if scheme == "posicao":
        return f"{chunk.doc_id}#{index}"
    digest = hashlib.sha256(f"{chunk.doc_id}\n{chunk.text}".encode()).hexdigest()[:16]
    return f"{chunk.doc_id}:{digest}"


def build_chunks(docs: list[Document], scheme: IdScheme = "conteudo") -> dict[str, tuple[Chunk, dict]]:
    """Chunks com id estável e metadados prontos para o Chroma (só str/int/float/bool)."""
    out: dict[str, tuple[Chunk, dict]] = {}
    for doc in docs:
        for i, chunk in enumerate(chunk_document(doc)):
            cid = chunk_id(chunk, i, scheme)
            findings = scan_injection(chunk.text)
            meta = {
                "doc_id": chunk.doc_id,
                "source": chunk.source,
                "article_ids": chunk.metadata.get("article_ids", ""),
                "acl": doc.metadata["acl"],
                "suspeito": bool(findings),
                "hash": hashlib.sha256(chunk.text.encode()).hexdigest()[:16],
            }
            out[cid] = (chunk, meta)
    return out


def sync(collection, embedder, docs: list[Document], scheme: IdScheme = "conteudo",
         batch_size: int = 64) -> SyncReport:
    """Deixa a coleção igual aos documentos, embeddando só o necessário.

    Com ids por conteúdo, "mudou" = id novo; com ids por posição, "mudou" = mesmo
    id com hash diferente. Nos dois casos o critério de re-embedding é o mesmo:
    o par (id, hash) não existe na coleção.
    """
    start = time.perf_counter()
    wanted = build_chunks(docs, scheme)
    existing = collection.get(include=["metadatas"])
    have = {i: m.get("hash") for i, m in zip(existing["ids"], existing["metadatas"], strict=True)}

    to_remove = [i for i in have if i not in wanted]
    to_upsert = [i for i, (_, meta) in wanted.items() if have.get(i) != meta["hash"]]
    if to_remove:
        collection.delete(ids=to_remove)
    for b in range(0, len(to_upsert), batch_size):
        ids = to_upsert[b : b + batch_size]
        texts = [wanted[i][0].text for i in ids]
        collection.upsert(
            ids=ids,
            embeddings=embedder.embed_documents(texts).tolist(),
            documents=texts,
            metadatas=[wanted[i][1] for i in ids],
        )
    return SyncReport(
        added=sum(i not in have for i in to_upsert),
        updated=sum(i in have for i in to_upsert),
        removed=len(to_remove),
        unchanged=len(wanted) - len(to_upsert),
        embedded=len(to_upsert),
        seconds=time.perf_counter() - start,
        quarantined=[m["source"] for _, m in wanted.values() if m["suspeito"]],
    )


def open_collection(path: Path, name: str = "capstone"):
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    # cosseno: os vetores do E5 são normalizados, e o score fica em [0, 2] como distância
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
