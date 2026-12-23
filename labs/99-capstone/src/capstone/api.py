"""API HTTP do serviço (FastAPI). Rode com ``uv run rag99 serve``.

Os grupos do usuário chegam no cabeçalho ``X-Grupos`` só para simplificar o
estudo. Em produção, eles vêm da identidade autenticada (um token JWT validado
pelo gateway, por exemplo), nunca de um campo que o próprio cliente preenche.
"""

from __future__ import annotations

from fastapi import FastAPI, Header
from pydantic import BaseModel

from .pipeline import Answer, RagService


class Pergunta(BaseModel):
    pergunta: str


class Resposta(BaseModel):
    resposta: str
    fontes: list[str]
    cache: bool
    bloqueada: bool
    trace_id: str


def create_app(service: RagService) -> FastAPI:
    app = FastAPI(title="RAG de legislação (projeto final)")

    @app.post("/perguntar", response_model=Resposta)
    def perguntar(body: Pergunta, x_grupos: str = Header(default="publico")) -> Resposta:
        groups = [g.strip() for g in x_grupos.split(",") if g.strip()]
        a: Answer = service.ask(body.pergunta, groups)
        return Resposta(resposta=a.text, fontes=a.sources, cache=a.cached, bloqueada=bool(a.blocked),
                        trace_id=a.trace_id)

    @app.get("/saude")
    def saude() -> dict:
        return {"status": "ok", "indice": service.index_version}

    return app
