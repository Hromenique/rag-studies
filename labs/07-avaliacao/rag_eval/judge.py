"""LLM-as-judge: um LLM avalia as respostas de outro (ou dele mesmo).

Dois juízes, no estilo das métricas do RAGAS:

- **correção**: a resposta concorda com a resposta de referência? (precisa do golden set)
- **fidelidade** (*faithfulness*): cada afirmação da resposta é sustentada pelo
  contexto recuperado? (não precisa de referência: dá para usar em produção)

Boas práticas aplicadas: escala curta e definida (0/1/2), pedir a justificativa
ANTES da nota, saída JSON validada por schema, temperatura 0, e cache.
E a principal: **avalie o avaliador** (ver ``meta_eval`` em run.py).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

CORRECTNESS_PROMPT = """\
Você é um avaliador rigoroso. Compare a RESPOSTA de um assistente com a RESPOSTA DE \
REFERÊNCIA para a mesma pergunta sobre legislação brasileira.

<pergunta>{question}</pergunta>
<referencia>{reference}</referencia>
<resposta>{answer}</resposta>

Critérios:
- nota 2 (correta): contém os fatos principais da referência (prazos, valores, condições) \
e não contradiz a referência;
- nota 1 (parcial): acerta parte dos fatos principais, ou é vaga demais, mas não contradiz;
- nota 0 (incorreta): contradiz a referência (prazo, valor ou regra diferente), \
responde outra coisa, ou diz que não encontrou a informação.
Detalhes extras corretos não tiram ponto. Escreva primeiro a justificativa (1 ou 2 frases), \
depois a nota."""

CORRECTNESS_SCHEMA = {
    "type": "object",
    "properties": {"justificativa": {"type": "string"}, "nota": {"type": "integer", "enum": [0, 1, 2]}},
    "required": ["justificativa", "nota"],
}

FAITHFULNESS_PROMPT = """\
Você verifica se uma resposta é sustentada por documentos. Divida a RESPOSTA em \
afirmações factuais curtas (no máximo 6) e, para cada uma, diga se os DOCUMENTOS a \
sustentam (true) ou não (false). Ignore frases que não afirmam fatos ("segundo os \
documentos", saudações) e os números de citação como [1].

<documentos>
{context}
</documentos>
<resposta>{answer}</resposta>"""

FAITHFULNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "afirmacoes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"texto": {"type": "string"}, "sustentada": {"type": "boolean"}},
                "required": ["texto", "sustentada"],
            },
        }
    },
    "required": ["afirmacoes"],
}


class Judge:
    def __init__(self, cache_file: Path, model: str | None = None) -> None:
        import ollama

        self.model = model or os.environ.get("RAG_JUDGE_MODEL", "gemma3:4b")
        self.client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
        self.cache_file = cache_file
        self.cache: dict[str, dict] = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    def _ask(self, prompt: str, schema: dict) -> dict:
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()[:16]
        if key not in self.cache:
            import ollama

            try:
                resp = self.client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    format=schema,  # o Ollama restringe a geração a JSON válido para este schema
                    think=False,
                    options={"num_ctx": 8192, "num_predict": 1500, "temperature": 0},
                )
                self.cache[key] = json.loads(resp.message.content)
            except json.JSONDecodeError:
                # saída cortada pelo limite de tokens: registra a falha em vez de derrubar a avaliação
                self.cache[key] = {"erro": "JSON inválido"}
            except ollama.ResponseError as e:
                # ex.: "token repeat limit reached" — o modelo entrou em laço repetindo texto
                self.cache[key] = {"erro": str(e)[:200]}
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps(self.cache, ensure_ascii=False, indent=1))
        return self.cache[key]

    def correctness(self, question: str, reference: str, answer: str) -> dict:
        out = self._ask(CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer),
                         CORRECTNESS_SCHEMA)
        out.setdefault("nota", None)
        return out

    def faithfulness(self, context: str, answer: str) -> dict:
        out = self._ask(FAITHFULNESS_PROMPT.format(context=context, answer=answer), FAITHFULNESS_SCHEMA)
        claims = out.get("afirmacoes", []) if "erro" not in out else []
        out["score"] = sum(c["sustentada"] for c in claims) / len(claims) if claims else None
        return out
