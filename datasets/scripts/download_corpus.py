"""Baixa e limpa o corpus de estudo: leis brasileiras sobre dados e internet.

Uso (da raiz do repositório):

    uv run python datasets/scripts/download_corpus.py          # Markdown limpo (versionado)
    uv run python datasets/scripts/download_corpus.py --pdf    # + PDFs oficiais em datasets/raw/ (lab 03)

Gera ``datasets/corpus/<id>.md``: um arquivo por lei, com cabeçalho e texto limpo.
O HTML bruto fica em ``datasets/raw/`` (não versionado).

Fonte: o "texto atualizado" do Centro de Documentação e Informação da Câmara
dos Deputados, que incorpora as alterações posteriores. (O site do Planalto
recusa conexões automatizadas vindas de fora do Brasil.)

Textos de lei não são protegidos por direito autoral no Brasil (Lei 9.610/1998,
art. 8º, IV), por isso podem ser redistribuídos aqui.

Este script é, ele mesmo, um exemplo da etapa de **carregamento e limpeza** do
pipeline de indexação (módulo 3): HTML legado, encoding antigo, texto revogado
riscado, notas editoriais e assinaturas — tudo isso é ruído para o RAG.
"""

from __future__ import annotations

import re
import sys
import urllib.request
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "datasets" / "raw"
OUT_DIR = ROOT / "datasets" / "corpus"

LAWS = [
    {
        "id": "lgpd",
        "title": "Lei nº 13.709, de 14 de agosto de 2018 — Lei Geral de Proteção de Dados Pessoais (LGPD)",
        "short_title": "LGPD",
        "url": "https://www2.camara.leg.br/legin/fed/lei/2018/lei-13709-14-agosto-2018-787077-normaatualizada-pl.html",
    },
    {
        "id": "marco-civil",
        "title": "Lei nº 12.965, de 23 de abril de 2014 — Marco Civil da Internet",
        "short_title": "Marco Civil da Internet",
        "url": "https://www2.camara.leg.br/legin/fed/lei/2014/lei-12965-23-abril-2014-778630-normaatualizada-pl.html",
    },
    {
        "id": "lai",
        "title": "Lei nº 12.527, de 18 de novembro de 2011 — Lei de Acesso à Informação (LAI)",
        "short_title": "LAI",
        "url": "https://www2.camara.leg.br/legin/fed/lei/2011/lei-12527-18-novembro-2011-611802-normaatualizada-pl.html",
    },
]

BLOCK_TAGS = {"p", "div", "br", "tr", "h1", "h2", "h3", "h4", "li", "table", "blockquote"}
SKIP_TAGS = {"script", "style", "head", "strike", "s", "del"}  # strike = texto revogado


class _TextExtractor(HTMLParser):
    """Extrai texto, ignorando trechos riscados (revogados) e quebrando parágrafos."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip_depth += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag in BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


# Notas editoriais, ex.: "(Parágrafo único acrescido pela Lei nº 13.853, de 8/7/2019)",
# "(Redação dada pela Lei nº ...)", "(Vide ...)". Todas citam um ato normativo.
EDITORIAL_NOTE = re.compile(
    r"\((?:[^()]*?\b(?:pel[oa]s?|na|no)\s+(?:Lei|Medida Provisória|Decreto|Emenda|ADI)|Vide|Vigência)"
    r"[^()]*(?:\([^()]*\)[^()]*)*\)",
    re.IGNORECASE,
)


def fetch(url: str, dest: Path) -> str:
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "rag-studies-corpus/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    raw = dest.read_bytes()
    match = re.search(rb'charset=["\']?([\w-]+)', raw[:2000])
    encoding = match.group(1).decode() if match else "windows-1252"
    return raw.decode(encoding, errors="replace")


def clean(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = unescape("".join(parser.parts))
    text = text.replace("\xa0", " ")
    text = EDITORIAL_NOTE.sub("", text)
    paragraphs = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        if para and para not in {".", "(VETADO).", "(VETADO)"}:
            paragraphs.append(para)

    # começa na epígrafe ("LEI Nº ...") e termina antes da assinatura ("Brasília, ...")
    start = next((i for i, p in enumerate(paragraphs) if re.match(r"^LEI N[ºo°]", p, re.IGNORECASE)), 0)
    end = next((i for i, p in enumerate(paragraphs) if i > start and p.startswith("Brasília,")), len(paragraphs))
    paragraphs = paragraphs[start:end]

    # parágrafos que ficaram vazios após remover notas (ex.: "Art. 4º ")
    paragraphs = [p for p in paragraphs if not re.fullmatch(r"Art\.\s*\d+[º°]?(-[A-Z])?\.?", p)]
    return "\n\n".join(paragraphs) + "\n"


def main() -> int:
    if "--pdf" in sys.argv:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        for law in LAWS:
            dest = RAW_DIR / f"{law['id']}.pdf"
            if not dest.exists():
                req = urllib.request.Request(law["url"].replace(".html", ".pdf"),
                                             headers={"User-Agent": "rag-studies-corpus/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    dest.write_bytes(resp.read())
            print(f"{law['id']:12s} PDF {dest.stat().st_size:9,d} bytes → {dest}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for law in LAWS:
        html = fetch(law["url"], RAW_DIR / f"{law['id']}.html")
        body = clean(html)
        n_articles = len(re.findall(r"(?m)^Art\.\s*\d+", body))
        header = "\n".join(
            [
                "---",
                f"title: \"{law['title']}\"",
                f"short_title: \"{law['short_title']}\"",
                f"source: {law['url']}",
                "---",
                "",
            ]
        )
        (OUT_DIR / f"{law['id']}.md").write_text(header + body, encoding="utf-8")
        print(f"{law['id']:12s} {n_articles:4d} artigos  {len(body):7,d} caracteres")
    return 0


if __name__ == "__main__":
    sys.exit(main())
