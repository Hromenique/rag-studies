"""Clientes de LLM: Ollama (local, padrão) e Claude (API da Anthropic, opcional).

O resto do pipeline só conhece o Protocol ``LLM``; o provedor é escolhido por
variável de ambiente:

    RAG_LLM_PROVIDER=ollama     (padrão) modelo local via Ollama, sem custo
    RAG_LLM_PROVIDER=anthropic  Claude via API; exige ANTHROPIC_API_KEY e créditos

    RAG_LLM_MODEL    modelo (padrão: gemma3:4b no Ollama, claude-opus-5-5 na Anthropic)
    OLLAMA_HOST      endereço do servidor Ollama (padrão: http://localhost:11434)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

DEFAULT_MODELS = {"ollama": "gemma3:4b", "anthropic": "claude-opus-5-5"}


@dataclass
class LLMResponse:
    text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    model: str


class LLM(Protocol):
    def generate(self, system: str, user: str) -> LLMResponse: ...


class OllamaLLM:
    """Modelo aberto rodando localmente no Ollama.

    Dois detalhes que mordem quem usa Ollama em RAG:

    - ``num_ctx``: a janela de contexto que o Ollama aloca. Se o prompt passar
      dela, o começo é **descartado em silêncio** — justamente onde estão as
      instruções e os primeiros documentos. Por isso fixamos um valor generoso.
    - ``think``: modelos como o Qwen3 podem "raciocinar" antes de responder.
      Melhora perguntas difíceis, mas em CPU multiplica o tempo de resposta.
      Alguns modelos (ex.: ``qwen3:4b``) raciocinam sempre e ignoram ``think=False``.
    - ``num_predict``: teto de tokens de saída, para um modelo "tagarela" não
      gerar milhares de tokens (a ~4 tokens/s em CPU, isso são minutos).
    """

    def __init__(
        self,
        model: str | None = None,
        num_ctx: int = int(os.environ.get("RAG_OLLAMA_NUM_CTX", "8192")),
        think: bool = os.environ.get("RAG_OLLAMA_THINK", "false").lower() == "true",
        num_predict: int = int(os.environ.get("RAG_OLLAMA_NUM_PREDICT", "1024")),
        host: str | None = None,
    ) -> None:
        import ollama

        self.client = ollama.Client(host=host or os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
        self.model = model or os.environ.get("RAG_LLM_MODEL", DEFAULT_MODELS["ollama"])
        self.num_ctx = num_ctx
        self.think = think
        self.num_predict = num_predict

    def generate(self, system: str, user: str) -> LLMResponse:
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            think=self.think,
            options={"num_ctx": self.num_ctx, "num_predict": self.num_predict},
        )
        prompt_tokens = response.prompt_eval_count or 0
        text = response.message.content or ""
        if prompt_tokens >= self.num_ctx:
            text += f"\n\n[aviso: o prompt ocupou toda a janela de {self.num_ctx} tokens e pode ter sido truncado]"
        if response.done_reason == "length":
            text += "\n\n[resposta cortada: limite de tokens atingido]"
        return LLMResponse(
            text=text,
            stop_reason=response.done_reason,
            input_tokens=prompt_tokens,
            output_tokens=response.eval_count or 0,
            model=f"ollama:{self.model}",
        )


class ClaudeLLM:
    """Gera respostas com Claude via API da Anthropic (exige créditos de API).

    - ``output_config.effort`` controla quanto o modelo raciocina antes de responder
      (os modelos Claude atuais sempre raciocinam; não há ``temperature``).
    - ``fallbacks="default"`` (beta): se o modelo recusar o pedido por política de
      segurança, a própria API tenta de novo com um modelo substituto, na mesma chamada.
    - ``stop_reason`` precisa ser verificado: ``max_tokens`` = resposta cortada;
      ``refusal`` = o modelo (e os substitutos) recusaram.
    """

    def __init__(self, model: str | None = None, effort: str | None = None, max_tokens: int = 16000):
        import anthropic

        self.client = anthropic.Anthropic()  # lê ANTHROPIC_API_KEY do ambiente
        self.model = model or os.environ.get("RAG_LLM_MODEL", DEFAULT_MODELS["anthropic"])
        self.effort = effort or os.environ.get("RAG_LLM_EFFORT", "medium")
        self.max_tokens = max_tokens

    def generate(self, system: str, user: str) -> LLMResponse:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            text = "[o modelo recusou responder a esta pergunta]"
        else:
            # a resposta é uma lista de blocos; juntamos só os de texto
            text = "".join(b.text for b in response.content if b.type == "text")
            if response.stop_reason == "max_tokens":
                text += "\n\n[resposta cortada: limite de max_tokens atingido]"
        return LLMResponse(
            text=text,
            stop_reason=response.stop_reason,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            model=response.model,
        )


def make_llm(provider: str | None = None) -> LLM:
    """Fábrica: escolhe o provedor por argumento ou pela variável RAG_LLM_PROVIDER."""
    provider = (provider or os.environ.get("RAG_LLM_PROVIDER", "ollama")).lower()
    if provider == "ollama":
        return OllamaLLM()
    if provider == "anthropic":
        return ClaudeLLM()
    raise ValueError(f"RAG_LLM_PROVIDER desconhecido: {provider!r} (use 'ollama' ou 'anthropic')")
