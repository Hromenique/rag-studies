"""Lab 10 — GraphRAG sobre o grafo de remissões das leis.

    uv run python run.py stats      # tamanho do grafo, artigos mais citados, figura
    uv run python run.py retrieval  # busca densa × densa + expansão pelo grafo (mesmo orçamento)
    uv run python run.py triples    # extração de triplas com LLM (estilo GraphRAG), 4 artigos
    uv run python run.py sql        # Text-to-SQL sobre uma tabela com os metadados dos artigos
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import networkx as nx
import numpy as np
from graph_rag.refs import LawGraph, build_graph

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "datasets" / "corpus"
FIG = ROOT / "docs" / "assets" / "img" / "m11-grafo-lgpd.png"
OUT = HERE / "outputs"


def load_graph() -> LawGraph:
    from rag_do_zero.documents import load_corpus

    return build_graph({d.doc_id: d.text for d in load_corpus(CORPUS)})


def short(node: str) -> str:
    doc, art = node.split(":")
    return {"lgpd": "LGPD", "lai": "LAI", "marco-civil": "MCI"}[doc] + f" art. {art}"


def cmd_stats() -> None:
    lg = load_graph()
    g = lg.graph
    articles = [n for n in g if ":" in n]
    cites = [(u, v) for u, v, d in g.edges(data=True) if d["kind"] == "cita"]
    print(f"{len(articles)} artigos, {len(cites)} remissões entre artigos, "
          f"{sum(d['kind'] == 'cita_lei' for *_, d in g.edges(data=True))} remissões a outra lei do corpus, "
          f"{sum(map(len, lg.external.values()))} remissões a normas fora do corpus")
    isolated = sum(1 for n in articles if g.degree(n) == 0)
    print(f"artigos sem nenhuma remissão (nem citam, nem são citados): {isolated} ({isolated / len(articles):.0%})")

    sub = g.subgraph(articles)
    pr = nx.pagerank(sub)
    top = sorted(articles, key=lambda n: (-sub.in_degree(n), -pr[n]))[:10]
    print("\nmais citados:")
    rows = []
    for n in top:
        first = lg.texts[n].split("\n")[0][:110]
        citers = ", ".join(short(c) for c in sub.predecessors(n))
        print(f"  {short(n):<14} citado por {sub.in_degree(n)}: {citers}\n      {first}")
        rows.append({"artigo": short(n), "citado_por": sub.in_degree(n), "pagerank": pr[n], "texto": first})
    OUT.mkdir(exist_ok=True)
    (OUT / "stats.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    plot(lg)


def plot(lg: LawGraph) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = lg.graph.subgraph([n for n in lg.graph if n.startswith("lgpd:")])
    n_lgpd = g.number_of_nodes()
    g = g.subgraph([n for n in g if g.degree(n) > 0])  # só quem participa de alguma remissão
    pos = nx.spring_layout(g.to_undirected(), seed=3, k=1.1)
    fig, ax = plt.subplots(figsize=(10, 7.2))
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#9aa0a6", width=0.8, arrowsize=8,
                           connectionstyle="arc3,rad=0.08", node_size=[120 + 140 * g.in_degree(n) for n in g])
    hub = {n for n in g if g.in_degree(n) >= 2}
    nx.draw_networkx_nodes(g, pos, ax=ax, nodelist=[n for n in g if n not in hub], node_color="#9cc3f5",
                           node_size=[120 + 140 * g.in_degree(n) for n in g if n not in hub],
                           edgecolors="white", linewidths=1.5)
    nx.draw_networkx_nodes(g, pos, ax=ax, nodelist=sorted(hub), node_color="#1f6fd1",
                           node_size=[120 + 140 * g.in_degree(n) for n in sorted(hub)],
                           edgecolors="white", linewidths=1.5)
    nx.draw_networkx_labels(g, pos, ax=ax, labels={n: n.split(":")[1] for n in g if n not in hub},
                            font_size=7, font_color="#202124")
    nx.draw_networkx_labels(g, pos, ax=ax, labels={n: n.split(":")[1] for n in hub}, font_size=8,
                            font_color="white", font_weight="bold")
    ax.set_title(f"LGPD: quem cita quem ({g.number_of_nodes()} artigos com remissões, "
                 f"{g.number_of_edges()} remissões)", loc="left", fontsize=12, fontweight="bold")
    ax.text(0, -0.02, "Seta: o artigo de origem cita o de destino. Tamanho e azul escuro: citado por 2 ou mais "
            "artigos. Os outros " + str(n_lgpd - g.number_of_nodes()) + " artigos da LGPD não citam nem são citados.", transform=ax.transAxes, fontsize=8,
            color="#5f6368", va="top", wrap=True)
    ax.axis("off")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)
    print(f"\nfigura: {FIG.relative_to(ROOT)}")


# ------------------------------------------------------------ recuperação com expansão pelo grafo


def cmd_retrieval() -> None:
    from rag_do_zero.documents import chunk_document, load_corpus
    from rag_do_zero.embeddings import SentenceTransformerEmbedder

    lg = load_graph()
    embedder = SentenceTransformerEmbedder()
    chunks = [c for d in load_corpus(CORPUS) for c in chunk_document(d)]
    M = embedder.embed_documents([c.text for c in chunks])
    nodes_of = [{f"{c.doc_id}:{a}" for a in c.metadata["article_ids"].split(",") if a} for c in chunks]
    chunks_of: dict[str, list[int]] = {}
    for i, ns in enumerate(nodes_of):
        for n in ns:
            chunks_of.setdefault(n, []).append(i)

    def expand(how: Callable[[str], list[str]], seed: int):
        def run(q_vec: np.ndarray, budget: int) -> list[int]:
            order = list(np.argsort(-(M @ q_vec)))
            picked = order[:seed]
            # candidatos: chunks dos artigos ligados (no grafo) aos artigos dos chunks-semente
            linked = {m for i in picked for n in nodes_of[i] if n in lg.graph for m in how(n)}
            cand = {j for n in linked for j in chunks_of.get(n, [])} - set(picked)
            ranked = sorted(cand, key=lambda j: -float(M[j] @ q_vec))  # entre os ligados, os mais parecidos
            extra = ranked[: budget - seed]
            rest = [i for i in order if i not in picked and i not in extra]
            return picked + extra + rest[: budget - seed - len(extra)]  # completa com a busca densa
        return run

    def dense(q_vec: np.ndarray, budget: int) -> list[int]:
        return list(np.argsort(-(M @ q_vec))[:budget])

    strategies = {
        "denso": lambda b: dense,
        "denso + remissões": lambda b: expand(lg.neighbors, seed=b - 2 if b == 5 else b - 3),
        "denso + mesma seção": lambda b: expand(lg.siblings, seed=b - 2 if b == 5 else b - 3),
    }
    def load(name: str) -> list[dict]:
        path = ROOT / "datasets" / "golden" / name
        return [i for i in map(json.loads, path.read_text().splitlines()) if i["answerable"]]

    results = []
    for set_name in ("qa.jsonl", "qa_multihop.jsonl"):
        items = load(set_name)
        print(f"\n== {set_name} ({len(items)} perguntas)")
        results += evaluate(set_name, items, strategies, embedder, nodes_of)
    OUT.mkdir(exist_ok=True)
    (OUT / "retrieval.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


def evaluate(set_name, items, strategies, embedder, nodes_of) -> list[dict]:
    q_vecs = {i["id"]: embedder.embed_query(i["question"]) for i in items}
    results = []
    for budget in (5, 8):
        for name, make in strategies.items():
            fn = make(budget)
            hit, recall, complete = [], [], []
            for item in items:
                got = {n for i in fn(q_vecs[item["id"]], budget) for n in nodes_of[i]}
                exp = {f"{e['doc']}:{e['article']}" for e in item["expected"]}
                hit.append(bool(exp & got))
                recall.append(len(exp & got) / len(exp))
                complete.append(exp <= got)
            row = {"conjunto": set_name, "orçamento": budget, "estratégia": name, "hit": float(np.mean(hit)),
                   "recall": float(np.mean(recall)), "contexto_completo": float(np.mean(complete))}
            results.append(row)
            print(f"k={budget}  {name:<22} hit={row['hit']:.1%}  recall={row['recall']:.1%}  "
                  f"todos os artigos esperados={row['contexto_completo']:.1%}")
    return results


# ------------------------------------------------------------ extração de triplas com LLM

TRIPLES_PROMPT = """\
Extraia um grafo de conhecimento do artigo de lei abaixo: as entidades (atores, \
documentos, direitos, obrigações, prazos, órgãos) e as relações entre elas, como triplas \
(origem, relação, destino). Use nomes curtos e a relação como verbo no infinitivo \
("deve comunicar", "pode solicitar"). No máximo 8 triplas.

{article}"""

TRIPLES_SCHEMA = {
    "type": "object",
    "properties": {"triplas": {"type": "array", "items": {
        "type": "object",
        "properties": {"origem": {"type": "string"}, "relacao": {"type": "string"}, "destino": {"type": "string"}},
        "required": ["origem", "relacao", "destino"]}}},
    "required": ["triplas"],
}

TRIPLE_ARTICLES = ["lgpd:18", "lgpd:48", "marco-civil:19", "lai:11"]


def cmd_triples() -> None:
    import ollama

    lg = load_graph()
    client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    model = os.environ.get("RAG_LLM_MODEL", "gemma3:4b")
    out = {}
    for node in TRIPLE_ARTICLES:
        resp = client.chat(model=model, messages=[{"role": "user", "content": TRIPLES_PROMPT.format(
            article=lg.texts[node][:3500])}], format=TRIPLES_SCHEMA, think=False,
            options={"temperature": 0, "num_ctx": 4096, "num_predict": 700})
        triples = json.loads(resp.message.content)["triplas"]
        out[node] = triples
        print(f"\n## {short(node)}  (remissões pelo regex: {', '.join(short(n) for n in lg.neighbors(node)) or 'nenhuma'})")
        for t in triples:
            print(f"  ({t['origem']}) —{t['relacao']}→ ({t['destino']})")
    OUT.mkdir(exist_ok=True)
    (OUT / "triples.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------ Text-to-SQL

SQL_SCHEMA = """\
CREATE TABLE artigos (
    lei TEXT,          -- 'LGPD', 'Marco Civil da Internet' ou 'LAI'
    artigo TEXT,       -- '18', '55-J'...
    capitulo TEXT,     -- ex.: 'Capítulo III — DOS DIREITOS DO TITULAR'
    secao TEXT,        -- '' quando o artigo não está numa seção
    vetado INTEGER,    -- 1 se o artigo foi vetado
    caracteres INTEGER,-- tamanho do texto do artigo
    citado_por INTEGER -- quantos artigos da mesma lei fazem remissão a ele
);"""

SQL_PROMPT = """\
Escreva UMA consulta SQLite (só SELECT) que responda à pergunta, usando esta tabela:

{schema}

Pergunta: {question}"""

SQL_QUESTIONS = [
    "Quantos artigos tem cada lei?",
    "Quais artigos da LAI foram vetados?",
    "Qual capítulo da LGPD tem mais artigos, e quantos?",
    "Quais são os 3 artigos mais citados por outros artigos, considerando as três leis?",
]

LAW_NAMES = {"lgpd": "LGPD", "marco-civil": "Marco Civil da Internet", "lai": "LAI"}


def build_db(lg: LawGraph, path: Path):
    import sqlite3

    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SQL_SCHEMA)
    rows = []
    for n, d in lg.graph.nodes(data=True):
        if ":" not in n:
            continue
        text = lg.texts[n]
        vetado = int(bool(__import__("re").match(r"Art\.\s*[\d\-A-Zº°]+\.?\s*\(VETADO\)", text)))
        rows.append((LAW_NAMES[d["doc"]], d["article"], d["chapter"], d["section"], vetado, len(text),
                     lg.graph.in_degree(n)))
    con.executemany("INSERT INTO artigos VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.commit()
    con.close()


def cmd_sql() -> None:
    import re
    import sqlite3

    import ollama

    lg = load_graph()
    db = OUT / "artigos.sqlite"
    OUT.mkdir(exist_ok=True)
    build_db(lg, db)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)  # somente leitura: o SQL gerado não altera nada
    client = ollama.Client(host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    schema = {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}
    out = []
    for q in SQL_QUESTIONS:
        resp = client.chat(model=os.environ.get("RAG_LLM_MODEL", "gemma3:4b"), think=False, format=schema,
                           messages=[{"role": "user", "content": SQL_PROMPT.format(schema=SQL_SCHEMA, question=q)}],
                           options={"temperature": 0, "num_ctx": 4096, "num_predict": 300})
        sql = json.loads(resp.message.content)["sql"].strip().rstrip(";")
        print(f"\n## {q}\n{sql}")
        if not re.match(r"(?is)^\s*(with|select)\b", sql):
            print("  recusado: só SELECT")
            out.append({"pergunta": q, "sql": sql, "erro": "não é SELECT"})
            continue
        try:
            rows = con.execute(sql).fetchmany(20)
            print("  →", rows)
            out.append({"pergunta": q, "sql": sql, "resultado": rows})
        except sqlite3.Error as e:
            print("  erro:", e)
            out.append({"pergunta": q, "sql": sql, "erro": str(e)})
    (OUT / "sql.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


COMMANDS = {"stats": cmd_stats, "retrieval": cmd_retrieval, "triples": cmd_triples, "sql": cmd_sql}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in COMMANDS:
        sys.exit(f"uso: python run.py {{{'|'.join(COMMANDS)}}}")
    COMMANDS[cmd]()
