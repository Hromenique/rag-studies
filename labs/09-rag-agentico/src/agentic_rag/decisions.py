"""As decisões que o LLM toma dentro do grafo, cada uma com saída estruturada.

Um agente é, na prática, um conjunto de pontos de decisão. Aqui cada decisão é uma
chamada de LLM com um schema Pydantic: o Ollama restringe a geração a JSON válido
para o schema (``format=``), e o código lê campos tipados em vez de procurar
"sim" ou "não" no texto. Isso funciona com o ``gemma3:4b``, que não tem tool calling.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .sources import LAB_DIR, ollama_host

# ---------------------------------------------------------------- schemas


class Route(BaseModel):
    justificativa: str = Field(description="uma frase")
    fonte: Literal["leis", "web"]


class LawRoute(BaseModel):
    """v2: em vez de escolher uma "fonte" abstrata, o modelo nomeia a lei; a rota sai disso."""

    tema: str = Field(description="o assunto da pergunta, em poucas palavras")
    lei: Literal["LGPD", "Marco Civil da Internet", "LAI", "nenhuma"]

    @property
    def fonte(self) -> str:
        return "web" if self.lei == "nenhuma" else "leis"

    @property
    def justificativa(self) -> str:
        return f"{self.tema} → {self.lei}"


class Grade(BaseModel):
    trecho: int
    relevante: bool


class Grades(BaseModel):
    avaliacoes: list[Grade]


class SearchQuery(BaseModel):
    consulta: str


class AnswerCheck(BaseModel):
    sustentada: bool = Field(description="cada afirmação da resposta aparece nos trechos")
    responde: bool = Field(description="a resposta responde à pergunta (recusar não é responder)")


# ---------------------------------------------------------------- prompts

ROUTE_PROMPT = """\
Você decide onde buscar a resposta de uma pergunta.

Base "leis": o texto integral de três leis brasileiras: a LGPD (Lei 13.709/2018, proteção de \
dados pessoais: direitos dos titulares, consentimento, controlador, ANPD, sanções, vazamentos), \
o Marco Civil da Internet (Lei 12.965/2014: neutralidade da rede, guarda de registros, \
responsabilidade por conteúdo de terceiros, remoção de conteúdo) e a Lei de Acesso à \
Informação (Lei 12.527/2011: pedidos de informação a órgãos públicos, prazos, recursos, sigilo).

"web": qualquer outro assunto, inclusive outras leis (trânsito, impostos, crimes, leis de \
outros países).

Pergunta: {question}"""

# v1 acima: com o gemma3:4b, acertou 73% e muitas vezes justificou "está na LAI" e decidiu "web".
# v2: uma pergunta mais concreta (qual lei?), com exemplos de tema por lei.
ROUTE_PROMPT_V2 = """\
Qual destas leis brasileiras trata do assunto da pergunta?

- LGPD (Lei 13.709/2018): dados pessoais em empresas e órgãos: direitos do titular (acesso, \
cópia, correção, eliminação), consentimento, bases legais como legítimo interesse, dados \
sensíveis e de crianças, encarregado, vazamentos, transferência internacional, ANPD, multas.
- Marco Civil da Internet (Lei 12.965/2014): uso da internet: direitos do usuário, \
neutralidade da rede (operadora tratar tráfego de forma diferente), guarda de registros de \
conexão e de acesso, responsabilidade de sites e redes sociais por conteúdo de usuários, remoção.
- LAI (Lei 12.527/2011): pedidos de informação a órgãos públicos: prazos de resposta, \
custos, motivação, recursos, informações sigilosas e seus graus e prazos.
- nenhuma: qualquer outro assunto (crimes e penas, trânsito, impostos, leis de outros países).

Pergunta: {question}"""

GRADE_PROMPT = """\
Para cada trecho abaixo, decida se ele contém informação útil para responder à pergunta. \
Seja rigoroso: tratar do mesmo tema geral não basta; o trecho precisa ajudar a responder.

Pergunta: {question}

{snippets}"""

REWRITE_PROMPT = """\
Os documentos internos não respondem à pergunta abaixo. Escreva uma consulta curta \
(3 a 6 palavras-chave, sem ponto de interrogação) para buscar a resposta na Wikipédia \
em português.

Pergunta: {question}"""

CHECK_PROMPT = """\
Verifique a resposta de um assistente.

<trechos>
{context}
</trechos>

Pergunta: {question}

Resposta: {answer}

"sustentada": todas as afirmações da resposta aparecem nos trechos? \
"responde": a resposta responde à pergunta? Dizer que não encontrou a informação NÃO é responder."""


# ---------------------------------------------------------------- cliente

# Uma decisão é qualquer função (prompt, schema) -> instância do schema.
# Nos testes, substituímos por uma função que devolve respostas prontas.
Decide = Callable[[str, type[BaseModel]], BaseModel]


class OllamaDecider:
    """Chama o Ollama com ``format=<json schema>`` e guarda as respostas em cache."""

    def __init__(self, model: str = "gemma3:4b", cache_file: Path | None = None) -> None:
        import ollama

        self.model = model
        self.client = ollama.Client(host=ollama_host())
        self.cache_file = cache_file or LAB_DIR / ".cache" / "decisions.json"
        self.cache: dict[str, dict] = (
            json.loads(self.cache_file.read_text(encoding="utf-8")) if self.cache_file.exists() else {}
        )
        self.calls = 0  # chamadas reais (fora do cache)

    def __call__(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        key = hashlib.sha256(f"{self.model}\n{schema.__name__}\n{prompt}".encode()).hexdigest()
        if key not in self.cache:
            resp = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format=schema.model_json_schema(),
                think=False,
                options={"temperature": 0, "num_ctx": 8192, "num_predict": 400},
            )
            self.cache[key] = json.loads(resp.message.content)
            self.calls += 1
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1), encoding="utf-8")
        return schema.model_validate(self.cache[key])
