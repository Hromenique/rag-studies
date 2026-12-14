"""Testes do lab 05. Os de banco rodam só se o docker compose estiver de pé."""
import socket

import numpy as np
import pytest
from ann_bench import recall_at_k, synthetic_embeddings
from vector_dbs.stores import ExactStore, Record

RECORDS = [Record(f"c{i}", "a" if i < 6 else "b", f"src {i}", f"texto {i}") for i in range(10)]
VECTORS = np.eye(10, 16, dtype="float32")


def test_synthetic_embeddings_are_normalized():
    xb, xq = synthetic_embeddings(500, 20)
    assert xb.shape == (500, 384) and xq.shape == (20, 384)
    assert np.allclose(np.linalg.norm(xb, axis=1), 1, atol=1e-5)


def test_recall_at_k():
    truth = np.arange(10)[None, :]
    assert recall_at_k(truth, truth) == 1.0
    assert recall_at_k(np.array([[0, 1, 2, 3, 4, 90, 91, 92, 93, 94]]), truth) == 0.5


def test_exact_store_filter():
    store = ExactStore()
    store.upsert(RECORDS, VECTORS)
    hits = store.search(VECTORS[7], 3, doc_id="b")
    assert hits[0].chunk_id == "c7" and all(h.doc_id == "b" for h in hits)


def _up(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("localhost", port)) == 0


@pytest.mark.parametrize("port,factory", [
    (5432, lambda: __import__("vector_dbs.stores", fromlist=["x"]).PgVectorStore(table="test_chunks")),
    (6333, lambda: __import__("vector_dbs.stores", fromlist=["x"]).QdrantStore(collection="test_chunks")),
])
def test_servers_agree_with_exact(port, factory):
    if not _up(port):
        pytest.skip("rode `docker compose up -d` para este teste")
    store = factory()
    store.upsert(RECORDS, VECTORS)
    hits = store.search(VECTORS[7], 3, doc_id="b")
    assert hits[0].chunk_id == "c7" and all(h.doc_id == "b" for h in hits)
    assert abs(hits[0].score - 1.0) < 1e-4


def test_chroma_agrees_with_exact(tmp_path):
    from vector_dbs.stores import ChromaStore
    store = ChromaStore(tmp_path)
    store.upsert(RECORDS, VECTORS)
    assert store.search(VECTORS[2], 1, doc_id="a")[0].chunk_id == "c2"
