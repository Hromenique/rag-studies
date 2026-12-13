# Lab 02: RAG do zero

É um RAG completo **sem framework**: numpy como banco vetorial, `sentence-transformers` para embeddings e um LLM local via Ollama (ou o Claude, opcional). A teoria está nos módulos 1 e 2.

## Uso

```bash
uv run rag02 index                         # chunking + embeddings do corpus (cache em .cache/)
uv run rag02 search "pergunta"             # só recuperação: sem LLM, sem custo
uv run rag02 ask "pergunta" --show-context # RAG completo
uv run rag02 chat                          # perguntas em loop
uv run rag02 eval -v                       # hit rate@k e MRR no golden set (sem LLM)
uv run --group dev pytest                  # testes, sem rede
```

Variáveis de ambiente:

| Variável | Padrão | Uso |
|---|---|---|
| `RAG_LLM_PROVIDER` | `ollama` | `ollama` (local) ou `anthropic` (API, exige créditos) |
| `RAG_LLM_MODEL` | `gemma3:4b` / `claude-opus-5-5` | modelo de geração |
| `OLLAMA_HOST` | `http://localhost:11434` | servidor do Ollama |
| `RAG_OLLAMA_NUM_CTX` | `8192` | janela de contexto alocada no Ollama |
| `RAG_OLLAMA_NUM_PREDICT` | `1024` | teto de tokens de saída no Ollama |
| `RAG_LLM_EFFORT` | `medium` | esforço de raciocínio do Claude |
| `ANTHROPIC_API_KEY` | (só com `anthropic`) | credencial da API |
| `RAG_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | modelo de embedding (exige reindexar ao trocar) |

Pré-requisito para `ask`/`chat`: Ollama rodando com o modelo baixado (`ollama pull gemma3:4b`).

## Mapa do código

| Arquivo | Etapa |
|---|---|
| `src/rag_do_zero/documents.py` | carregar + chunking com sobreposição + metadados |
| `src/rag_do_zero/embeddings.py` | embedder real (E5 com prefixos) e falso (testes) |
| `src/rag_do_zero/index.py` | busca exata por produto escalar + persistência |
| `src/rag_do_zero/prompt.py` | prompt com documentos em XML e regras de citação |
| `src/rag_do_zero/llm.py` | clientes Ollama e Claude atrás de uma interface `LLM` |
| `src/rag_do_zero/pipeline.py` | indexação e consulta |
| `src/rag_do_zero/cli.py` | linha de comando e avaliação |

Os desafios estão em `docs/labs.md`.
