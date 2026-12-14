# Lab 06: recuperação avançada

Compara, no mesmo golden set e com os mesmos chunks do lab 02: busca densa, BM25, busca híbrida (RRF), reranking com cross-encoder, multi-query e HyDE. Teoria no módulo 6.

```bash
uv run python run.py --no-llm   # sem LLM (~3 min em CPU)
uv run python run.py            # inclui multi-query e HyDE com o Ollama (1ª vez ~20 min; depois usa .cache/)
uv run python run.py --bge      # acrescenta o reranker BAAI/bge-reranker-v2-m3 (download de 2,2 GB)
uv run --group dev pytest
```

| Arquivo | O que tem |
|---|---|
| `advanced_retrieval/lexical.py` | BM25 do zero, com tokenização para português |
| `advanced_retrieval/fusion.py` | Reciprocal Rank Fusion e MMR |
| `advanced_retrieval/query_llm.py` | multi-query e HyDE com cache das respostas do LLM |
| `run.py` | as técnicas, a avaliação nos dois conjuntos (golden e lexical) e a figura |

O conjunto lexical (`datasets/golden/qa_lexical.jsonl`) tem 12 consultas com números de artigo, siglas e termos exatos.
