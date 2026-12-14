"""``rag09 ask "pergunta"``: roda o grafo agêntico e mostra o caminho percorrido.

``rag09 agent "pergunta"``: roda o agente ReAct e mostra as chamadas de ferramenta.
"""

from __future__ import annotations

import argparse
import time


def cmd_ask(args) -> None:
    from rag_langchain.chain import make_chat_model

    from .decisions import OllamaDecider
    from .graph import Config, build_graph
    from .sources import label, make_law_retriever, search_wikipedia

    config = Config(route=not args.no_route, grade=not args.no_grade, check=not args.no_check)
    graph = build_graph(make_law_retriever(), search_wikipedia, make_chat_model(), OllamaDecider(), config)
    t0 = time.perf_counter()
    out = graph.invoke({"question": args.question})
    for step in out["trace"]:
        print("  ·", step)
    print(f"\n{out['answer']}\n")
    for i, d in enumerate(out["docs"], 1):
        print(f"[{i}] {label(d)}")
    print(f"\n{out['llm_calls']} chamadas de LLM, {time.perf_counter() - t0:.0f} s")


def cmd_agent(args) -> None:
    from langchain_core.messages import AIMessage, ToolMessage

    from .react import build_agent
    from .sources import make_law_retriever

    agent = build_agent(make_law_retriever())
    t0 = time.perf_counter()
    out = agent.invoke({"messages": [("user", args.question)]})
    for m in out["messages"]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for c in m.tool_calls:
                print(f"  · {c['name']}({c['args']})")
        elif isinstance(m, ToolMessage):
            print(f"    ↳ {len(m.content)} caracteres")
    print(f"\n{out['messages'][-1].content}\n\n{time.perf_counter() - t0:.0f} s")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag09")
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("ask", help="grafo agêntico (rotear, avaliar, web, checar)")
    p.add_argument("question")
    p.add_argument("--no-route", action="store_true")
    p.add_argument("--no-grade", action="store_true")
    p.add_argument("--no-check", action="store_true")
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser("agent", help="agente ReAct com tool calling")
    p.add_argument("question")
    p.set_defaults(func=cmd_agent)
    args = parser.parse_args()
    args.func(args)
