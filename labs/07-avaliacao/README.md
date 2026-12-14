# Lab 07: avaliação

Avalia o RAG do lab 02 em camadas, das métricas baratas às caras. Teoria no módulo 9.

```bash
uv run python run.py retrieval   # hit rate, MRR, precisão e nDCG @5 (segundos)
uv run python run.py generate    # respostas do golden set com o Ollama (cache em outputs/answers.jsonl)
uv run python run.py judge       # LLM-as-judge: correção (vs. referência) e fidelidade (vs. contexto)
uv run python run.py meta        # avalia o juiz em pares com nota conhecida
uv run python run.py report      # outputs/report.json
uv run python run.py gate        # portão de regressão contra thresholds.json (exit 1 se cair)
uv run python run.py all
uv run --group dev pytest
```

| Variável | Padrão | Uso |
|---|---|---|
| `RAG_LLM_MODEL` / `RAG_LLM_PROVIDER` | `gemma3:4b` / `ollama` | o sistema avaliado |
| `RAG_JUDGE_MODEL` | `gemma3:4b` | o juiz (use um modelo maior se puder) |
