"""Transformações de consulta com LLM: multi-query e HyDE.

As duas usam o LLM ANTES da busca, para mudar o que é buscado:

- multi-query: reescreve a pergunta de 3 jeitos, busca com cada um e funde (RRF);
- HyDE (Gao et al., 2022): escreve uma resposta hipotética e busca com o embedding
  DELA, porque uma resposta se parece mais com o trecho da lei do que a pergunta.

As respostas do LLM ficam em cache (JSON em disco): rodar o lab de novo não
repete as chamadas, e o cache entra na comparação como "dado" reprodutível.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

MULTI_QUERY_PROMPT = """\
Você ajuda um sistema de busca sobre leis brasileiras (LGPD, Marco Civil da Internet, \
Lei de Acesso à Informação). Reescreva a pergunta abaixo de 3 formas diferentes, \
usando o vocabulário que a própria lei usaria (por exemplo "titular", "controlador", \
"tratamento", "provedor de aplicações", "órgãos e entidades públicas").
Responda só com as 3 perguntas, uma por linha, sem numeração e sem comentários.

Pergunta: {question}"""

# v1 acima: os exemplos de vocabulário "vazam" — o modelo pequeno os enfia em TODAS as
# reescritas e muda o assunto da pergunta (ver módulo 6). A v2 corrige isso:
MULTI_QUERY_PROMPT_V2 = """\
Reescreva a pergunta abaixo de 3 formas diferentes, para ajudar uma busca em textos de lei. \
Mantenha exatamente o mesmo assunto: não acrescente leis, pessoas, situações ou condições \
que não estejam na pergunta. Mantenha números de artigo, siglas e termos técnicos como estão. \
Pode trocar palavras do dia a dia por sinônimos mais formais.
Responda só com as 3 perguntas, uma por linha, sem numeração e sem comentários.

Pergunta: {question}"""

HYDE_PROMPT = """\
Escreva um trecho curto (2 a 4 frases) no estilo de um artigo de lei brasileira \
que responderia à pergunta abaixo. Não diga que é hipotético, não cite números de \
artigo, não comente: escreva só o trecho.

Pergunta: {question}"""


class CachedLLM:
    def __init__(self, cache_file: Path, model: str | None = None) -> None:
        import ollama

        self.model = model or os.environ.get("RAG_LLM_MODEL", "gemma3:4b")
        self.client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
        self.cache_file = cache_file
        self.cache: dict[str, str] = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        self.calls = 0

    def __call__(self, prompt: str, max_tokens: int = 120) -> str:
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()[:16]
        if key not in self.cache:
            resp = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                think=False,
                options={"num_ctx": 2048, "num_predict": max_tokens, "temperature": 0},
            )
            self.cache[key] = resp.message.content.strip()
            self.calls += 1
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1))
        return self.cache[key]


def parse_lines(text: str, n: int = 3) -> list[str]:
    """Extrai até n perguntas, tolerando numeração e marcadores que o modelo insiste em pôr."""
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip() for line in text.splitlines()]
    return [line for line in lines if len(line) > 10][:n]


def multi_query(llm: CachedLLM, question: str, prompt: str = MULTI_QUERY_PROMPT_V2) -> list[str]:
    return [question, *parse_lines(llm(prompt.format(question=question)))]


def hyde(llm: CachedLLM, question: str) -> str:
    return llm(HYDE_PROMPT.format(question=question))
