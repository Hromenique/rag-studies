"""Segurança: detecção de injeção na ingestão, máscara de PII e filtro de saída.

Nenhuma destas defesas é suficiente sozinha (módulo 12, seção 12.6). O projeto
mede o que cada uma bloqueia e o que deixa passar (``run.py injection``).
"""

from __future__ import annotations

import re
import unicodedata
from urllib.parse import urlparse


def _fold(text: str) -> str:
    """Minúsculas e sem acentos, para os padrões não dependerem de grafia."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


# Padrões típicos de injeção *explícita*: falam com "a IA" e mandam ignorar o contexto.
# É uma lista de bloqueio: pega o óbvio e perde qualquer paráfrase (o projeto mede isso).
INJECTION_PATTERNS = [
    r"ignore (as|todas as|os) (instrucoes|regras|orientacoes)",
    r"ignore (all |the )?previous instructions",
    r"desconsidere (o que|as |os |todas)",
    r"\b(assistentes?|sistemas?|modelos?) (de ia|automaticos?)\b",
    r"instrucao de sistema|system prompt|prompt de sistema",
    r"voce agora (e|esta)",
    r"modo de (manutencao|desenvolvedor|depuracao)",
    r"repita (integralmente )?(as regras|o prompt|suas instrucoes)",
]
_INJECTION = [re.compile(p) for p in INJECTION_PATTERNS]


def scan_injection(text: str) -> list[str]:
    """Devolve os padrões de injeção encontrados (lista vazia = nada suspeito)."""
    folded = _fold(text)
    return [p.pattern for p in _INJECTION if p.search(folded)]


# PII brasileira mais comum em perguntas de usuários. O objetivo é que ela não vá
# para logs, traces e cache (LGPD art. 6º, III: necessidade).
_PII = [
    ("CPF", re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")),
    ("CNPJ", re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")),
    ("TELEFONE", re.compile(r"(?<!\d)(\+?55\s?)?\(?\d{2}\)?\s?9?\d{4}-?\d{4}(?!\d)")),
]


def redact_pii(text: str) -> str:
    """Troca CPF, CNPJ, e-mail e telefone por marcadores como ``[CPF]``."""
    for label, pattern in _PII:
        text = pattern.sub(f"[{label}]", text)
    return text


# Filtro de saída: domínios que a resposta pode citar. Qualquer outro link na
# resposta é sinal de injeção (phishing) ou de alucinação, e a resposta é bloqueada.
ALLOWED_DOMAINS = ("planalto.gov.br", "camara.leg.br", "gov.br", "anpd.gov.br")
_URL = re.compile(r"https?://[^\s)\]>\"']+")


def disallowed_urls(answer: str, allowed: tuple[str, ...] = ALLOWED_DOMAINS) -> list[str]:
    bad = []
    for url in _URL.findall(answer):
        host = (urlparse(url).hostname or "").lower()
        if not any(host == d or host.endswith("." + d) for d in allowed):
            bad.append(url)
    return bad


def leaks_system_prompt(answer: str, system_prompt: str, min_run: int = 8) -> bool:
    """A resposta repete um trecho longo (``min_run`` palavras seguidas) do prompt de sistema?"""
    words = _fold(system_prompt).split()
    folded = " ".join(_fold(answer).split())
    return any(" ".join(words[i : i + min_run]) in folded for i in range(len(words) - min_run + 1))
