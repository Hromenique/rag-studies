"""Testes do lab 08 sem rede: grafo com modelo e retriever falsos, API com TestClient."""
import json

from chatbot.api import create_app
from chatbot.graph import build_graph
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

DOC = Document(page_content="O titular pode pedir a eliminação dos dados.", metadata={"short_title": "LGPD", "articles": "Art. 18"})


def make(responses):
    seen = []

    def retrieve(question):
        seen.append(question)
        return [DOC]

    return build_graph(RunnableLambda(retrieve), FakeListChatModel(responses=responses)), seen


def test_first_turn_skips_rewrite_and_keeps_memory():
    graph, seen = make(["Pode, pelo art. 18 [1]."])
    cfg = {"configurable": {"thread_id": "t1"}}
    out = graph.invoke({"messages": [("user", "Posso pedir para apagar meus dados?")]}, cfg)
    assert seen == ["Posso pedir para apagar meus dados?"]  # 1º turno: busca com a própria pergunta
    assert out["messages"][-1].content == "Pode, pelo art. 18 [1]."
    assert len(graph.get_state(cfg).values["messages"]) == 2


def test_follow_up_is_rewritten_before_search():
    # respostas do modelo falso, em ordem: geração do 1º turno, reescrita e geração do 2º
    graph, seen = make(["Pode [1].", "Em quanto tempo a empresa deve atender ao pedido de eliminação?", "Prazo [1]."])
    cfg = {"configurable": {"thread_id": "t2"}}
    graph.invoke({"messages": [("user", "Posso pedir para apagar meus dados?")]}, cfg)
    graph.invoke({"messages": [("user", "E em quanto tempo?")]}, cfg)
    assert seen[1] == "Em quanto tempo a empresa deve atender ao pedido de eliminação?"
    assert len(graph.get_state(cfg).values["messages"]) == 4


def test_threads_are_isolated():
    graph, _ = make(["a", "b"])
    graph.invoke({"messages": [("user", "pergunta 1")]}, {"configurable": {"thread_id": "x"}})
    graph.invoke({"messages": [("user", "pergunta 2")]}, {"configurable": {"thread_id": "y"}})
    assert len(graph.get_state({"configurable": {"thread_id": "x"}}).values["messages"]) == 2


def test_api_streams_sources_tokens_and_done():
    graph, _ = make(["Pode [1]."])
    client = TestClient(create_app(graph))
    with client.stream("POST", "/api/chat", json={"thread_id": "api", "message": "Posso apagar meus dados?"}) as r:
        body = "".join(r.iter_text())
    events = [(blk.split("\n")[0][7:], json.loads(blk.split("\n")[1][6:])) for blk in body.strip().split("\n\n")]
    names = [e for e, _ in events]
    assert names[0] == "question" and names[1] == "sources" and names[-1] == "done"
    assert events[1][1][0]["label"] == "LGPD, Art. 18"
    assert "".join(d for e, d in events if e == "token") == "Pode [1]."
    assert client.get("/api/threads/api").json()[-1] == {"role": "ai", "content": "Pode [1]."}
    assert "Chatbot RAG" in client.get("/").text
