# Lab 05: bancos vetoriais

Teoria no módulo 5; roteiro e desafios em `docs/labs.md`.

## Parte 1: busca aproximada medida (sem Docker)

```bash
uv run python ann_bench.py            # FAISS: Flat, HNSW, IVF, IVF-PQ em 100 mil vetores sintéticos (~2 min)
uv run python ann_bench.py --n 20000  # versão rápida
```

## Parte 2: o mesmo corpus em Chroma, pgvector e Qdrant

```bash
docker compose up -d                  # Postgres 17 + pgvector, Qdrant
uv run python compare_stores.py       # indexação, concordância com a busca exata, filtros, armadilha do pós-filtro
uv run --group dev pytest             # testes de banco são pulados sem os containers
docker compose down -v                # para e apaga os volumes
```

| Variável | Padrão |
|---|---|
| `PG_DSN` | `postgresql://rag:rag@localhost:5432/rag` |
| `QDRANT_URL` | `http://localhost:6333` |

A senha `rag` do compose é só para estudo local.
