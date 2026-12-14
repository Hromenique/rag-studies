"""Agente ReAct com tool calling: o próprio modelo decide quais ferramentas chamar.

No grafo de ``graph.py``, o fluxo é fixo e o LLM só toma decisões pontuais
(rota, relevância, checagem). Aqui é o contrário: o modelo recebe a descrição das
ferramentas e, em laço, escolhe chamar uma, lê o resultado e decide se chama outra
ou responde. Mais flexível (perguntas com várias partes, comparações) e menos
previsível (custo, latência e caminho variam a cada pergunta).

Precisa de um modelo com tool calling: o ``gemma3:4b`` não tem; usamos o
``qwen3:4b-instruct`` (``RAG_AGENT_MODEL`` para trocar).
"""

from __future__ import annotations

import os

from langchain_core.tools import tool

from .sources import label, ollama_host, search_wikipedia

AGENT_PROMPT = """\
Você é um assistente que responde perguntas para profissionais de tecnologia, em português do Brasil.

Ferramentas:
- buscar_leis: texto da LGPD, do Marco Civil da Internet e da Lei de Acesso à Informação.
- buscar_wikipedia: qualquer outro assunto.

Regras:
1. Antes de responder, busque. Para uma pergunta com várias partes, faça uma busca para cada parte.
2. Responda só com o que as ferramentas devolveram e cite a fonte entre colchetes, \
ex.: [LGPD, Art. 18] ou [Wikipédia: Habeas data].
3. Se as buscas não trouxerem a resposta, diga que não encontrou."""


def make_tools(retriever):
    @tool
    def buscar_leis(consulta: str) -> str:
        """Busca trechos da LGPD (proteção de dados pessoais), do Marco Civil da Internet e da
        Lei de Acesso à Informação. Use uma consulta curta, em português."""
        docs = retriever.invoke(consulta)
        return "\n\n".join(f"[{label(d)}]\n{d.page_content}" for d in docs)

    @tool
    def buscar_wikipedia(consulta: str) -> str:
        """Busca na Wikipédia em português. Use para assuntos fora das três leis
        (outras leis, crimes, impostos, conceitos gerais). Use palavras-chave."""
        docs = search_wikipedia(consulta)
        return "\n\n".join(f"[{label(d)}]\n{d.page_content}" for d in docs) or "Nada encontrado."

    return [buscar_leis, buscar_wikipedia]


def make_agent_model():
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=os.environ.get("RAG_AGENT_MODEL", "qwen3:4b-instruct"),
        base_url=ollama_host(),
        num_ctx=16384,  # o histórico cresce a cada resultado de ferramenta
        num_predict=1024,
        temperature=0,
        reasoning=False,
    )


def build_agent(retriever, model=None):
    from langchain.agents import create_agent

    return create_agent(model or make_agent_model(), make_tools(retriever), system_prompt=AGENT_PROMPT)
