"""Lab 05, parte 2 — o mesmo corpus em Chroma, pgvector e Qdrant.

    docker compose up -d            # pgvector + Qdrant
    uv run python compare_stores.py

Passos:
1. indexa os chunks do lab 02 nos três bancos (e em numpy, como gabarito);
2. roda o golden set nos quatro e confere se o top-5 coincide com o exato;
3. mostra a mesma consulta com filtro de metadados em cada um;
4. demonstra a armadilha do pós-filtro no pgvector (``hnsw.iterative_scan``).
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from rag_do_zero.documents import chunk_document, load_corpus
from rag_do_zero.embeddings import SentenceTransformerEmbedder
from vector_dbs.stores import ChromaStore, ExactStore, PgVectorStore, QdrantStore, Record

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
K = 5


def main() -> None:
    embedder = SentenceTransformerEmbedder()
    chunks = [c for doc in load_corpus(ROOT / "datasets" / "corpus") for c in chunk_document(doc)]
    records = [Record(c.chunk_id, c.doc_id, c.source, c.text) for c in chunks]
    vectors = embedder.embed_documents([c.text for c in chunks])
    print(f"{len(records)} chunks, {vectors.shape[1]} dimensões\n")

    stores = [ExactStore(), ChromaStore(HERE / ".cache" / "chroma"), PgVectorStore(), QdrantStore()]
    print("1) Indexação")
    for store in stores:
        t0 = time.perf_counter()
        store.upsert(records, vectors)
        print(f"   {store.name:14s} {time.perf_counter() - t0:6.2f}s")

    golden = [json.loads(x) for x in (ROOT / "datasets" / "golden" / "qa.jsonl").read_text().splitlines() if x.strip()]
    queries = [embedder.embed_query(g["question"]) for g in golden]

    print(f"\n2) Golden set ({len(golden)} perguntas): concordância do top-{K} com a busca exata e latência")
    exact = [[h.chunk_id for h in stores[0].search(q, K)] for q in queries]
    for store in stores:
        times, overlap = [], []
        for q, truth in zip(queries, exact):
            t0 = time.perf_counter()
            hits = store.search(q, K)
            times.append((time.perf_counter() - t0) * 1000)
            overlap.append(len({h.chunk_id for h in hits} & set(truth)) / K)
        print(f"   {store.name:14s} concordância={statistics.mean(overlap):6.1%}   "
              f"latência mediana={statistics.median(times):6.2f} ms")

    question = "Quais são os prazos de resposta a um pedido de acesso à informação?"
    q = embedder.embed_query(question)
    print(f"\n3) Filtro de metadados — \"{question}\"")
    for doc_id in (None, "lai", "lgpd"):
        print(f"   filtro doc_id={doc_id!r}")
        for store in stores[1:]:
            hits = store.search(q, 3, doc_id=doc_id)
            print(f"      {store.name:9s} " + " | ".join(f"{h.source} ({h.score:.3f})" for h in hits))

    print("\n4) A armadilha do pós-filtro (pgvector)")
    pg = stores[2]
    pg_post_filter_demo(pg, q)


def pg_post_filter_demo(pg: PgVectorStore, q) -> None:
    """HNSW acha os ef_search vizinhos mais próximos e SÓ DEPOIS aplica o WHERE.

    Com filtro seletivo (poucos chunks do Marco Civil perto de uma pergunta sobre
    a LAI) e ef_search pequeno, sobram menos linhas do que o LIMIT pediu. O
    pgvector 0.8 criou a "varredura iterativa": continua andando no grafo até
    completar o LIMIT. No pgvector 1.0 ela vem ligada por padrão (strict_order).
    """
    # force_rollback: tudo o que mudarmos aqui (inclusive o DROP INDEX) é desfeito no fim
    with pg.conn.transaction(force_rollback=True):
        # sem o índice B-tree em doc_id, o Postgres usa o HNSW e filtra depois
        pg.conn.execute("DROP INDEX IF EXISTS chunks_doc_id_idx")
        pg.conn.execute("SET LOCAL enable_seqscan = off")  # com 150 linhas o planner preferiria varrer tudo
        pg.conn.execute("SET LOCAL hnsw.ef_search = 10")
        for mode in ("off", "strict_order"):
            pg.conn.execute(f"SET LOCAL hnsw.iterative_scan = {mode}")
            hits = pg.search(q, 10, doc_id="marco-civil")
            print(f"   ef_search=10, iterative_scan={mode:12s} → pediu 10, voltaram {len(hits)}")
        plan = pg.conn.execute(
            "EXPLAIN SELECT chunk_id FROM chunks WHERE doc_id = 'marco-civil' ORDER BY embedding <=> %s LIMIT 10", (q,)
        ).fetchall()
    nodes = [row[0].strip().split("  (")[0].lstrip("-> ") for row in plan]
    print("   plano: " + " → ".join(n for n in nodes if not n.startswith(("Order By", "Sort Key")))[:160])


if __name__ == "__main__":
    main()
