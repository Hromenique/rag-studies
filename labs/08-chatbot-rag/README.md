# Lab 08: chatbot RAG

Chatbot conversacional sobre o índice do lab 03: grafo LangGraph (`condense → retrieve → generate`) com memória por conversa, API FastAPI com streaming (SSE) e uma página web. Teoria nos módulos 7 e 8.

```bash
uv run chatbot                         # http://localhost:8000 (cria o índice do lab 03 se não existir)
HOST=0.0.0.0 uv run chatbot            # para acessar de fora de um container/sandbox
uv run --group dev pytest              # grafo e API com modelo e retriever falsos
```

```bash
# a API direto, sem a página
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
     -d '{"thread_id": "t1", "message": "Posso pedir para apagar meus dados?"}'
curl localhost:8000/api/threads/t1     # histórico salvo pelo checkpointer
```

Usa as mesmas variáveis de ambiente do lab 03 e mais `RAG_K` (trechos por pergunta, padrão 4), `HOST` e `PORT`.

| Arquivo | O que tem |
|---|---|
| `src/chatbot/graph.py` | estado, nós e grafo; prompt de reescrita da pergunta |
| `src/chatbot/api.py` | FastAPI: `/api/chat` em SSE, `/api/threads/{id}`, página estática |
| `src/chatbot/static/index.html` | interface: streaming, fontes, pergunta reescrita, citações destacadas |
