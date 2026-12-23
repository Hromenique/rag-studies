# Estudos de RAG

Material de estudo sobre **Retrieval-Augmented Generation**, da teoria à produção:

- **Teoria** em `docs/`: site MkDocs com diagramas, gráficos gerados por código, autoavaliação e referências.
- **Prática** em `labs/`: subprojetos executáveis (Python, mais um bônus em Java), todos sobre o mesmo corpus (legislação brasileira de dados e internet) e o mesmo golden set.
- **Projeto final** em `labs/99-capstone/`: um RAG com as práticas de produção, cada uma medida.
- **Plano** completo em [`PLANO.md`](PLANO.md).

## Começo rápido

```bash
uv sync --all-packages --all-groups                       # dependências (site + labs)
uv run python datasets/scripts/download_corpus.py         # corpus
uv run --group docs mkdocs serve -a 0.0.0.0:8000          # material em http://localhost:8000

cd labs/02-rag-do-zero
ollama pull gemma3:4b                                     # LLM local (https://ollama.com)
uv run rag02 index && uv run rag02 ask "Quais são os direitos do titular de dados?"
```

Detalhes em [`docs/como-estudar.md`](docs/como-estudar.md).

## Estrutura

```
docs/                 teoria (MkDocs Material)
  assets/scripts/     scripts que geram as figuras (uv run --group figures python ...)
labs/
  01-embeddings-playground/   embeddings na prática
  02-rag-do-zero/             RAG sem framework (numpy + Ollama)
  03-rag-langchain/           o mesmo com LangChain + Chroma
  04-chunking-lab/            sete estratégias de chunking medidas
  05-vector-dbs/              ANN (FAISS) e Chroma × pgvector × Qdrant (docker compose)
  06-retrieval-avancado/      BM25, híbrido (RRF), rerank, multi-query, HyDE
  07-avaliacao/               métricas, LLM-as-judge, meta-avaliação, portão de regressão
  08-chatbot-rag/             chatbot com memória: LangGraph + FastAPI (SSE) + página web
  09-rag-agentico/            roteamento, CRAG, Self-RAG, agente ReAct (tool calling), servidor MCP
  10-graphrag/                grafo de remissões, expansão pelo grafo, triplas por LLM, Text-to-SQL
  11-rag-java/                bônus: o RAG do lab 02 em Java 21 + LangChain4j (ONNX, pgvector), via Maven
  99-capstone/                projeto final: ingestão incremental, ACL, defesas contra injeção, cache, traces, portão no CI
datasets/
  scripts/            download e limpeza do corpus
  corpus/             leis em Markdown (domínio público)
  raw/                HTML e PDFs oficiais baixados (não versionados)
  golden/             perguntas de referência para avaliação
```
