"""Grafo de remissões: "nos termos do art. 7º desta Lei" vira a aresta art. X → art. 7.

Leis são um caso raro em que o grafo de conhecimento vem quase de graça: as
relações entre artigos estão escritas no texto, com uma sintaxe bem regular. Não
precisa de LLM, só de regex (e de cuidado com as exceções).

Ids dos artigos seguem o lab 02: "18", "55-J" (sem º), e o nó do grafo é
"lgpd:18". Remissões a outras normas ("art. 1º da Lei nº 12.527", "art. 173 da
Constituição") não viram aresta entre artigos: viram uma remissão externa.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import networkx as nx

ARTICLE_HEADER = re.compile(r"^Art\.\s*(\d+)[º°]?(?:-([A-Z]))?", re.MULTILINE)
# "art. 7º", "arts. 7º e 11", "arts. 52, 53 e 54", "art. 55-J"
REFERENCE = re.compile(r"\barts?\.\s*(\d+[º°]?(?:-[A-Z])?(?:\s*(?:,|e|a|ou)\s*\d+[º°]?(?:-[A-Z])?)*)", re.IGNORECASE)
# o que vem logo depois da remissão diz se ela é externa ("da Lei nº 9.507", "do Código Civil"...)
EXTERNAL = re.compile(
    r"^\s*,?\s*(?:caput\s*,?\s*)?(?:e\s+seguintes\s*,?\s*)?(?:d[aoe]s?\s+|na\s+|no\s+)"
    r"(?:Lei|Decreto|Constitui|Código|Medida|Emenda|Regimento|Ato)",
    re.IGNORECASE,
)
# remissões a outras leis do corpus pelo número
LAW_NUMBERS = {"13.709": "lgpd", "12.965": "marco-civil", "12.527": "lai"}
LAW_REFERENCE = re.compile(r"Lei\s+n[º°o]\s*(\d{2}\.\d{3})")


def article_id(num: str, letter: str | None = None) -> str:
    num = re.sub(r"[º°]", "", num)
    return f"{num}-{letter}" if letter else num


STRUCTURE = re.compile(r"^(CAPÍTULO|Seção|SEÇÃO)\s+([IVXLC]+(?:-[A-Z])?)\s*$", re.MULTILINE)


def article_structure(text: str) -> dict[str, tuple[str, str]]:
    """{id do artigo: (capítulo, seção)}, ex.: ("CAPÍTULO III — DOS DIREITOS DO TITULAR", "")."""
    events = sorted(
        [(m.start(), "struct", m) for m in STRUCTURE.finditer(text)]
        + [(m.start(), "art", m) for m in ARTICLE_HEADER.finditer(text)],
        key=lambda e: e[0],
    )
    chapter = section = ""
    out: dict[str, tuple[str, str]] = {}
    for _, kind, m in events:
        if kind == "struct":
            following = text[m.end():].lstrip("\n").split("\n", 1)[0].strip()  # o título vem na linha seguinte
            name = f"{m.group(1).capitalize() if m.group(1) != 'CAPÍTULO' else 'Capítulo'} {m.group(2)}"
            name = f"{name} — {following}" if following and not following.startswith("Art.") else name
            if m.group(1) == "CAPÍTULO":
                chapter, section = name, ""
            else:
                section = name
        else:
            out.setdefault(article_id(m.group(1), m.group(2)), (chapter, section))
    return out


def split_articles(text: str) -> dict[str, str]:
    """Texto de uma lei → {id do artigo: texto do artigo} (na ordem da lei)."""
    heads = list(ARTICLE_HEADER.finditer(text))
    articles: dict[str, str] = {}
    for h, nxt in zip(heads, [*heads[1:], None], strict=True):
        aid = article_id(h.group(1), h.group(2))
        if aid not in articles:  # a 1ª ocorrência vale (redações alteradas aparecem só uma vez no corpus limpo)
            articles[aid] = text[h.start(): nxt.start() if nxt else len(text)].strip()
    return articles


def _expand(group: str) -> list[str]:
    """'7º e 11' → ['7', '11']; '52 a 54' → ['52', '53', '54']."""
    ids, prev = [], None
    for token, sep in re.findall(r"(\d+[º°]?(?:-[A-Z])?)\s*(,|e|a|ou)?", group):
        aid = re.sub(r"[º°]", "", token)
        if prev is not None and prev[1] == "a" and aid.isdigit() and prev[0].isdigit():
            ids.extend(str(n) for n in range(int(prev[0]) + 1, int(aid)))
        ids.append(aid)
        prev = (aid, sep)
    return ids


def find_references(article_text: str) -> tuple[list[str], list[str]]:
    """Devolve (artigos citados da mesma lei, trechos de remissões externas)."""
    internal, external = [], []
    body = ARTICLE_HEADER.sub("", article_text, count=1)  # o próprio cabeçalho não é remissão
    for m in REFERENCE.finditer(body):
        tail = body[m.end(): m.end() + 60]
        if EXTERNAL.match(tail):
            external.append((m.group(0) + tail).split(";")[0][:80])
            continue
        internal.extend(_expand(m.group(1)))
    return list(dict.fromkeys(internal)), external


@dataclass
class LawGraph:
    graph: nx.DiGraph
    texts: dict[str, str] = field(default_factory=dict)  # nó → texto do artigo
    external: dict[str, list[str]] = field(default_factory=dict)

    def neighbors(self, node: str) -> list[str]:
        """Artigos citados pelo nó e artigos que citam o nó (só artigos, não leis inteiras)."""
        both = [*self.graph.successors(node), *self.graph.predecessors(node)]
        return [n for n in dict.fromkeys(both) if ":" in n]

    def siblings(self, node: str) -> list[str]:
        """Artigos da mesma seção (ou do mesmo capítulo, se não houver seção), na ordem da lei."""
        a = self.graph.nodes[node]
        field_, value = ("section", a["section"]) if a["section"] else ("chapter", a["chapter"])
        return [n for n, d in self.graph.nodes(data=True)
                if n != node and ":" in n and d.get("doc") == a["doc"] and d.get(field_) == value]


def build_graph(laws: dict[str, str]) -> LawGraph:
    """``laws``: {doc_id: texto da lei} → grafo dirigido "artigo cita artigo"."""
    g = nx.DiGraph()
    texts, external = {}, {}
    for doc_id, text in laws.items():
        structure = article_structure(text)
        for aid, body in split_articles(text).items():
            node = f"{doc_id}:{aid}"
            chapter, section = structure.get(aid, ("", ""))
            g.add_node(node, doc=doc_id, article=aid, chapter=chapter, section=section)
            texts[node] = body
    for node, body in texts.items():
        doc_id, aid = node.split(":", 1)
        cited, ext = find_references(body)
        for target in cited:
            tnode = f"{doc_id}:{target}"
            if tnode != node and tnode in g:
                g.add_edge(node, tnode, kind="cita")
        for num in LAW_REFERENCE.findall(body):
            other = LAW_NUMBERS.get(num)
            if other and other != doc_id:
                g.add_edge(node, other, kind="cita_lei")  # nó da lei inteira
                g.nodes[other].setdefault("doc", other)
        if ext:
            external[node] = ext
    return LawGraph(g, texts, external)
