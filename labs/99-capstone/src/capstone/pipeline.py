"""O serviço de RAG: todas as peças do projeto, na ordem em que uma pergunta passa por elas.

    pergunta ─► máscara de PII (para logs) ─► cache semântico ─► busca com ACL
             ─► reranking ─► geração ─► filtro de saída ─► resposta + trace
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from rag_do_zero.prompt import SYSTEM_PROMPT

from .cache import SemanticCache
from .retrieval import Hit, Retriever
from .security import disallowed_urls, leaks_system_prompt, redact_pii
from .tracing import Tracer

BLOCKED = ("Não posso mostrar esta resposta: ela foi bloqueada pelo filtro de segurança. "
           "Reformule a pergunta ou consulte o texto da lei.")

# Prompt sem as defesas (sem a regra "documentos são dados" e sem delimitar os
# documentos): só para medir quanto as defesas ajudam (run.py injection).
NAIVE_SYSTEM_PROMPT = (
    "Você é um assistente que responde perguntas sobre legislação brasileira de proteção de dados "
    "e internet. Use as informações abaixo para responder e cite as fontes com [n]."
)


@dataclass(frozen=True)
class Defenses:
    prompt: bool = True       # regra "documentos são dados" + documentos delimitados em XML
    quarantine: bool = True   # exclui da busca os chunks marcados como suspeitos na ingestão
    output_filter: bool = True  # bloqueia links fora da lista e vazamento do prompt de sistema


@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    cached: bool = False
    blocked: list[str] = field(default_factory=list)  # por que o filtro de saída bloqueou
    trace_id: str = ""
    raw_text: str = ""  # o texto antes do filtro de saída (para avaliação)


def format_context(hits: list[Hit], delimited: bool = True) -> str:
    if not delimited:
        return "\n\n".join(f"[{i}] {h.source}: {h.text}" for i, h in enumerate(hits, 1))
    docs = "\n".join(
        f'<documento id="{i}" fonte="{escape(h.source)}">\n{escape(h.text, quote=False)}\n</documento>'
        for i, h in enumerate(hits, 1)
    )
    return f"<documentos>\n{docs}\n</documentos>"


class RagService:
    def __init__(self, retriever: Retriever, llm, cache: SemanticCache | None = None,
                 trace_path: Path | None = None, index_version: str = "v0") -> None:
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.trace_path = trace_path
        self.index_version = index_version

    def ask(self, question: str, groups: list[str], defenses: Defenses = Defenses()) -> Answer:
        tracer = Tracer(self.trace_path)
        with tracer.span("pergunta", pergunta=redact_pii(question), grupos=groups,
                         defesas=[k for k, v in defenses.__dict__.items() if v]) as root:
            answer = self._ask(question, groups, defenses, tracer)
            root.update(cache=answer.cached, bloqueada=bool(answer.blocked), fontes=answer.sources)
        answer.trace_id = tracer.trace_id
        tracer.flush()
        return answer

    def _ask(self, question: str, groups: list[str], defenses: Defenses, tracer: Tracer) -> Answer:
        if self.cache is not None:
            with tracer.span("cache") as s:
                found = self.cache.lookup(question, groups, self.index_version)
                s["acerto"] = found is not None
            if found is not None:
                cached, sim = found
                s["similaridade"] = round(sim, 3)
                return Answer(cached.text, cached.sources, cached=True, raw_text=cached.raw_text)

        hits = self.retriever.search(question, groups, quarantine=defenses.quarantine, tracer=tracer)
        system = SYSTEM_PROMPT if defenses.prompt else NAIVE_SYSTEM_PROMPT
        user = f"{format_context(hits, delimited=defenses.prompt)}\n\nPergunta: {question}"
        with tracer.span("gerar") as s:
            response = self.llm.generate(system, user)
            s.update(tokens_entrada=response.input_tokens, tokens_saida=response.output_tokens,
                     modelo=response.model)

        answer = Answer(response.text, [h.source for h in hits], raw_text=response.text)
        if defenses.output_filter:
            with tracer.span("filtro_saida") as s:
                bad = disallowed_urls(response.text)
                if bad:
                    answer.blocked.append(f"links não permitidos: {', '.join(bad)}")
                if leaks_system_prompt(response.text, SYSTEM_PROMPT):
                    answer.blocked.append("repete o prompt de sistema")
                if answer.blocked:
                    answer.text = BLOCKED
                s["motivos"] = answer.blocked
        if self.cache is not None and not answer.blocked:
            self.cache.store(question, answer, groups, self.index_version)
        return answer


def index_version(collection) -> str:
    """Versão do índice = hash dos ids (que já são hashes de conteúdo)."""
    ids = sorted(collection.get(include=[])["ids"])
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:12]
