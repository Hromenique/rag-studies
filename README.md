# Estudos de RAG

Material de estudo sobre **Retrieval-Augmented Generation**, da teoria à produção:

- **Teoria** em `docs/`: site MkDocs com diagramas, gráficos gerados por código, autoavaliação e referências.
- **Prática** em `labs/`: subprojetos Python executáveis, todos sobre o mesmo corpus (legislação brasileira de dados e internet) e o mesmo golden set.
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
  01-embeddings-playground/
  02-rag-do-zero/
datasets/
  scripts/            download e limpeza do corpus
  corpus/             leis em Markdown (domínio público)
  golden/             perguntas de referência para avaliação
```
