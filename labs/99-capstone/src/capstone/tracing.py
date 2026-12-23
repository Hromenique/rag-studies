"""Tracing mínimo: cada pergunta vira um *trace* com *spans* cronometrados, em JSON Lines.

É o mesmo modelo de dados do OpenTelemetry e das ferramentas de observabilidade
de LLM (LangSmith, Langfuse, Phoenix): trace → spans com início, duração e
atributos. Aqui é um arquivo local, para ver o formato sem instalar nada; em
produção, exporte para uma dessas ferramentas.

Regra: a pergunta vai para o trace **já mascarada** (sem CPF, e-mail...). Logs são
a primeira fonte de vazamento de PII em sistemas de LLM.
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class Tracer:
    def __init__(self, path: Path | None = None, trace_id: str | None = None) -> None:
        self.path = path
        self.trace_id = trace_id or uuid.uuid4().hex[:12]
        self.spans: list[dict] = []

    @contextmanager
    def span(self, name: str, **attrs):
        record = {"trace_id": self.trace_id, "span": name, **attrs}
        start = time.perf_counter()
        try:
            yield record  # o chamador pode acrescentar atributos durante o span
        finally:
            record["ms"] = round((time.perf_counter() - start) * 1000, 1)
            self.spans.append(record)

    def flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for s in self.spans:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        self.spans.clear()


class NullTracer(Tracer):
    def __init__(self) -> None:
        super().__init__(None, "-")
