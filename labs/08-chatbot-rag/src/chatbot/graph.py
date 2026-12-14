"""O chatbot como um grafo do LangGraph.

    START → condense → retrieve → generate → END

- **condense**: se já houve conversa, reescreve a pergunta de acompanhamento
  ("e quanto tempo isso leva?") como uma pergunta autônoma, que a busca entende;
- **retrieve**: busca no índice Chroma do lab 03 com a pergunta autônoma;
- **generate**: responde com os documentos + o histórico recente, citando [n].

O estado da conversa (mensagens, último contexto) é salvo por um *checkpointer*
a cada passo, separado por ``thread_id``: é a "memória" do chatbot. Aqui ela fica
em memória (``InMemorySaver``); em produção, use o checkpointer de Postgres ou
Redis do LangGraph.

Por que um grafo e não uma cadeia LCEL? Para este fluxo linear, LCEL bastaria.
O grafo paga a conta quando aparecem desvios (pular a busca em "obrigado!",
tentar de novo com outra consulta se nada relevante voltou — o RAG agêntico do
módulo 10) e quando é preciso persistir e retomar o estado.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from rag_langchain.chain import SYSTEM_PROMPT, format_docs

HISTORY_TURNS = 3  # quantas trocas anteriores entram no prompt de geração

CONDENSE_PROMPT = """\
Dado o histórico de uma conversa e uma nova mensagem do usuário, reescreva a nova \
mensagem como uma pergunta autônoma, que possa ser entendida sem o histórico \
(substitua "isso", "ela", "e quanto a…" pelo assunto a que se referem). Se a \
mensagem já for autônoma, repita-a sem mudanças. Responda só com a pergunta.

<historico>
{history}
</historico>
<nova_mensagem>{question}</nova_mensagem>"""


class ChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # add_messages ACRESCENTA, não substitui
    question: str  # pergunta autônoma usada na busca
    docs: list[Document]


def _transcript(messages: list[AnyMessage]) -> str:
    role = {"human": "Usuário", "ai": "Assistente"}
    return "\n".join(f"{role.get(m.type, m.type)}: {m.content}" for m in messages)


def build_graph(retriever: Runnable, llm: BaseChatModel, checkpointer=None):
    def condense(state: ChatState) -> dict:
        *history, last = state["messages"]
        if not history:
            return {"question": last.content}
        prompt = CONDENSE_PROMPT.format(history=_transcript(history[-2 * HISTORY_TURNS:]), question=last.content)
        rewritten = llm.invoke([HumanMessage(prompt)]).content.strip()
        return {"question": rewritten or last.content}

    def retrieve(state: ChatState) -> dict:
        return {"docs": retriever.invoke(state["question"])}

    def generate(state: ChatState) -> dict:
        history = state["messages"][:-1]  # a última é a pergunta atual, que vai reescrita abaixo
        messages = [
            SystemMessage(SYSTEM_PROMPT),
            *history[-2 * HISTORY_TURNS:],  # histórico curto: contexto da conversa sem estourar a janela
            HumanMessage(f"{format_docs(state['docs'])}\n\nPergunta: {state['question']}"),
        ]
        answer = llm.invoke(messages)
        return {"messages": [AIMessage(answer.content)]}

    graph = StateGraph(ChatState)
    graph.add_node("condense", condense)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "condense")
    graph.add_edge("condense", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
