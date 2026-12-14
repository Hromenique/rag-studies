# Lab 03: o mesmo RAG com LangChain

O RAG do lab 02 reescrito com LangChain: `Document`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `Chroma` e uma cadeia LCEL com `ChatOllama`. A teoria está nos módulos 1, 3 e 4; o roteiro completo, em `docs/labs.md`.

## Uso

```bash
uv run python ../../datasets/scripts/download_corpus.py --pdf   # PDFs oficiais (para compare-sources)
uv run rag03 index [--source markdown|pdf|pdf-limpo]            # indexa no Chroma (.cache/)
uv run rag03 search "pergunta"                                  # só recuperação
uv run rag03 ask "pergunta" [--stream]                          # cadeia LCEL completa
uv run rag03 eval [-v] [--source ...]                           # hit rate@k e MRR
uv run rag03 compare-sources                                    # Markdown × PDF cru × PDF limpo
uv run --group dev pytest                                       # testes, sem rede
```

As variáveis de ambiente são as mesmas do lab 02 (`RAG_LLM_PROVIDER`, `RAG_LLM_MODEL`, `OLLAMA_HOST`, `RAG_OLLAMA_NUM_CTX`, `RAG_OLLAMA_NUM_PREDICT`, `RAG_EMBEDDING_MODEL`).

## Mapa do código

| Arquivo | O que faz |
|---|---|
| `src/rag_langchain/loaders.py` | Markdown e PDF → `Document`, com offsets de página; limpeza de texto de PDF |
| `src/rag_langchain/indexing.py` | splitter, metadados de artigo e página, embeddings E5, Chroma |
| `src/rag_langchain/chain.py` | prompt, formatação do contexto, escolha do modelo e a cadeia LCEL |
| `src/rag_langchain/cli.py` | comandos `index`, `search`, `ask`, `eval`, `compare-sources` |
