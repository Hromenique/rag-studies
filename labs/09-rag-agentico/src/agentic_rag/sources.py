"""As duas fontes que os agentes consultam.

- **Leis**: o índice Chroma do lab 03 (LGPD, Marco Civil, LAI).
- **Wikipédia em português**: a "busca na web" do CRAG. Escolhida por não exigir
  chave de API; num sistema real, use um buscador (Tavily, Brave, Bing...).

As consultas à Wikipédia ficam em cache em ``.cache/wikipedia.json``: o lab fica
reprodutível e funciona sem rede depois da primeira execução.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from html import escape
from pathlib import Path

from langchain_core.documents import Document

LAB_DIR = Path(__file__).resolve().parents[2]
WIKI_CACHE = LAB_DIR / ".cache" / "wikipedia.json"
WIKI_API = "https://pt.wikipedia.org/w/api.php"
USER_AGENT = "rag-studies-lab/0.1 (material de estudo; https://github.com)"


def make_law_retriever(k: int = 4):
    """Retriever do lab 03 (cria o índice na primeira execução, como o lab 08)."""
    from rag_langchain.cli import load_docs, persist_dir
    from rag_langchain.indexing import (
        build_vector_store,
        make_embeddings,
        open_vector_store,
        split_documents,
    )

    embeddings = make_embeddings()
    directory = persist_dir("markdown")
    if directory.exists():
        store = open_vector_store(directory, embeddings)
    else:
        store = build_vector_store(split_documents(load_docs("markdown")), directory, embeddings)
    return store.as_retriever(search_kwargs={"k": k})


def _wiki_get(params: dict) -> dict:
    import httpx

    resp = httpx.get(WIKI_API, params={"format": "json", "formatversion": "2", **params},
                     headers={"User-Agent": USER_AGENT}, timeout=20)
    resp.raise_for_status()
    return resp.json()


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


def _stems(text: str) -> set[str]:
    # radical grosseiro (5 letras): "invasão" e "invade" viram "invas"/"invad"; "pena" e "penas", "pena"
    return {w[:5] for w in re.findall(r"[a-z0-9]{3,}", _fold(text))}


def refine(text: str, query: str, max_chars: int) -> str:
    """Refinamento de conhecimento (CRAG): fica só com os parágrafos mais ligados à consulta.

    Uma página da web inteira é longa e quase toda irrelevante. Ordenamos os parágrafos
    pela sobreposição de radicais com a consulta, pegamos os melhores até ``max_chars``
    e os devolvemos na ordem original. O 1º parágrafo (a definição) sempre entra.
    """
    paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 40]
    if not paragraphs:
        return ""
    q = _stems(query)
    ranked = sorted(range(1, len(paragraphs)), key=lambda i: -len(q & _stems(paragraphs[i])))
    chosen, size = [0], len(paragraphs[0])
    for i in ranked:
        if size + len(paragraphs[i]) > max_chars or not q & _stems(paragraphs[i]):
            continue
        chosen.append(i)
        size += len(paragraphs[i])
    return "\n".join(paragraphs[i] for i in sorted(chosen))[:max_chars]


def search_wikipedia(query: str, n: int = 2, max_chars: int = 1500) -> list[Document]:
    """Busca na Wikipédia em português e devolve, dos ``n`` primeiros artigos, os trechos ligados à consulta."""
    cache = json.loads(WIKI_CACHE.read_text(encoding="utf-8")) if WIKI_CACHE.exists() else {}
    key = f"{n}|{query}"
    if key not in cache:
        hits = _wiki_get({"action": "query", "list": "search", "srsearch": query, "srlimit": n})
        titles = [h["title"] for h in hits["query"]["search"]]
        pages = []
        for title in titles:  # texto completo: uma página por requisição (limite da API)
            data = _wiki_get({"action": "query", "prop": "extracts", "explaintext": "1", "titles": title})
            pages.append({"title": title, "text": data["query"]["pages"][0].get("extract", "")})
        cache[key] = pages
        WIKI_CACHE.parent.mkdir(parents=True, exist_ok=True)
        WIKI_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    docs = []
    for p in cache[key]:
        text = refine(p["text"], query, max_chars)
        if text:
            docs.append(Document(page_content=text, metadata={
                "origin": "web", "title": p["title"],
                "url": "https://pt.wikipedia.org/wiki/" + p["title"].replace(" ", "_")}))
    return docs


def label(doc: Document) -> str:
    """Rótulo para citação: 'LGPD, Art. 18' ou 'Wikipédia: Lei Carolina Dieckmann'."""
    if doc.metadata.get("origin") == "web":
        return f"Wikipédia: {doc.metadata['title']}"
    title = doc.metadata.get("short_title") or doc.metadata.get("title", "")
    articles = doc.metadata.get("articles")
    return f"{title}, {articles}" if articles else title


def format_docs(docs: list[Document]) -> str:
    parts = [
        f'<documento id="{i}" fonte="{escape(label(d))}">\n{escape(d.page_content, quote=False)}\n</documento>'
        for i, d in enumerate(docs, 1)
    ]
    return "<documentos>\n" + "\n".join(parts) + "\n</documentos>"


def ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://localhost:11434")
