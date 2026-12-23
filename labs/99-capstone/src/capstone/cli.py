"""Linha de comando do projeto final.

    uv run rag99 ingest                       sincroniza o índice com os documentos
    uv run rag99 ask "pergunta" [--grupos publico,interno]
    uv run rag99 serve                        API em http://localhost:8099
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag99", description="Projeto final: RAG de produção")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="sincroniza o índice (incremental)")
    p = sub.add_parser("ask", help="faz uma pergunta")
    p.add_argument("question")
    p.add_argument("--grupos", default="publico", help="grupos do usuário, separados por vírgula")
    p = sub.add_parser("serve", help="sobe a API HTTP")
    p.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()

    if args.command == "ingest":
        from .app import CHROMA_DIR, SOURCES, make_embedder
        from .ingest import load_sources, open_collection, sync

        report = sync(open_collection(CHROMA_DIR), make_embedder(), load_sources(SOURCES))
        print(report)
        for source in report.quarantined:
            print(f"  quarentena: {source}")
    elif args.command == "ask":
        from .app import make_service

        service = make_service()
        a = service.ask(args.question, args.grupos.split(","))
        print(a.text)
        if a.blocked:
            print(f"\n[bloqueada: {'; '.join(a.blocked)}]")
        print("\nFontes:")
        for i, s in enumerate(a.sources, 1):
            print(f"  [{i}] {s}")
        print(f"\ntrace {a.trace_id} em outputs/traces.jsonl")
    else:
        import uvicorn

        from .api import create_app
        from .app import make_service

        uvicorn.run(create_app(make_service()), host="0.0.0.0", port=args.port)
