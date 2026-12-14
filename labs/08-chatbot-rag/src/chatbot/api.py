"""API HTTP do chatbot com streaming (Server-Sent Events) e uma página web.

    uv run chatbot                       # http://localhost:8000
    POST /api/chat  {"thread_id": "...", "message": "..."}  → text/event-stream

Eventos enviados, nesta ordem:
    event: question   a pergunta autônoma usada na busca (depois da reescrita)
    event: sources    as fontes recuperadas, numeradas como no prompt
    event: token      pedaços da resposta, conforme o modelo gera
    event: done       fim

Para um dev Java: é o equivalente a um endpoint Spring WebFlux devolvendo
``Flux<ServerSentEvent>``. O LangGraph entrega as atualizações do grafo e os
tokens do LLM; a API só traduz para SSE.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage
from pydantic import BaseModel

STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    thread_id: str
    message: str


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(graph) -> FastAPI:
    from rag_langchain.chain import source_label

    app = FastAPI(title="Chatbot RAG — lab 08")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.post("/api/chat")
    async def chat(req: ChatRequest) -> StreamingResponse:
        config = {"configurable": {"thread_id": req.thread_id}}

        async def events() -> AsyncIterator[str]:
            inputs = {"messages": [HumanMessage(req.message)]}
            # "updates": o que cada nó devolveu; "messages": tokens do LLM conforme são gerados
            async for mode, payload in graph.astream(inputs, config, stream_mode=["updates", "messages"]):
                if mode == "updates":
                    for node, update in payload.items():
                        if node == "condense":
                            yield sse("question", update["question"])
                        elif node == "retrieve":
                            yield sse("sources", [{"id": i, "label": source_label(d), "text": d.page_content[:400]}
                                                  for i, d in enumerate(update["docs"], 1)])
                else:
                    chunk, meta = payload
                    # só os pedaços em streaming (AIMessageChunk); a mensagem final completa
                    # que o nó grava no estado também passa por aqui e seria duplicada
                    if meta.get("langgraph_node") == "generate" and isinstance(chunk, AIMessageChunk) and chunk.content:
                        yield sse("token", chunk.content)
            yield sse("done", None)

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/api/threads/{thread_id}")
    def history(thread_id: str) -> list[dict]:
        """O histórico salvo pelo checkpointer: prova de que a memória é do servidor."""
        state = graph.get_state({"configurable": {"thread_id": thread_id}})
        return [{"role": m.type, "content": m.content} for m in state.values.get("messages", [])]

    return app


def make_default_graph():
    from rag_langchain.chain import make_chat_model
    from rag_langchain.cli import load_docs, persist_dir
    from rag_langchain.indexing import (
        build_vector_store,
        make_embeddings,
        open_vector_store,
        split_documents,
    )

    from .graph import build_graph

    embeddings = make_embeddings()
    directory = persist_dir("markdown")
    if directory.exists():
        store = open_vector_store(directory, embeddings)
    else:  # primeira execução: cria o mesmo índice do lab 03
        store = build_vector_store(split_documents(load_docs("markdown")), directory, embeddings)
    k = int(os.environ.get("RAG_K", "4"))
    return build_graph(store.as_retriever(search_kwargs={"k": k}), make_chat_model())


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"Chatbot em http://localhost:{port}")
    uvicorn.run(create_app(make_default_graph()), host=os.environ.get("HOST", "127.0.0.1"), port=port)
