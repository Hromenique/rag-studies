"""BM25 em ~40 linhas: a busca por palavras que embeddings não substituem.

BM25 (Robertson & Zaragoza, 2009) pontua um documento somando, para cada termo da
consulta que aparece nele:

    IDF(termo) × tf × (k1 + 1) / (tf + k1 × (1 − b + b × |doc| / média|doc|))

- IDF: termos raros ("pseudonimização") valem muito; comuns ("dados") valem pouco;
- tf satura: a 10ª ocorrência vale bem menos que a 1ª (controlado por ``k1``);
- documentos longos são penalizados (controlado por ``b``).

Em produção, use o BM25 do seu banco (Elasticsearch, OpenSearch, Postgres FTS,
Qdrant/Weaviate com vetores esparsos) ou bibliotecas como ``bm25s``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

# Palavras muito frequentes que só atrapalham a busca léxica (lista curta e didática).
STOPWORDS = {"a", "ao", "aos", "as", "à", "às", "com", "como", "da", "das", "de", "do", "dos", "e", "é", "em", "entre", "na", "nas", "no", "nos", "o", "os", "ou", "para", "pela", "pelas", "pelo", "pelos", "por", "qual", "quais", "que", "se", "sem", "ser", "seu", "sua", "seus", "suas", "um", "uma", "uns", "umas", "meu", "minha", "meus", "minhas", "eu", "me", "ele", "ela", "eles", "elas", "isso", "este", "esta", "esse", "essa", "lei", "art"}


def fold(text: str) -> str:
    """minúsculas e sem acentos: 'Pseudonimização' → 'pseudonimizacao'."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    """Tokens alfanuméricos sem stopwords; mantém números e ids como '55-j'."""
    tokens = re.findall(r"\d+(?:-[a-z])?|[a-z]+", fold(text))
    # radical simplório: corta plural em 's' (dados→dado). Stemmers de verdade: RSLP, Snowball.
    return [t[:-1] if len(t) > 4 and t.endswith("s") else t for t in tokens if t not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        n = len(self.docs)
        df = Counter(term for d in self.docs for term in d)
        # IDF do Lucene/BM25+ (sempre positivo)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out
