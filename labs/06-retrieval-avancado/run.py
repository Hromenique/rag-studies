"""Lab 06 — técnicas de recuperação avançada medidas no golden set.

    uv run python run.py              # todas (a 1ª vez chama o LLM: ~25 min em CPU; depois, cache)
    uv run python run.py --no-llm     # só as técnicas sem LLM (~2 min)
    uv run python run.py --bge        # acrescenta o reranker BAAI/bge-reranker-v2-m3 (2,2 GB)

Dois conjuntos de perguntas:
- golden: as 33 perguntas respondíveis do golden set, em linguagem de cidadão;
- lexical: 12 consultas com números de artigo, siglas e termos exatos
  (datasets/golden/qa_lexical.jsonl), onde a busca por palavras deveria brilhar.

Todas as técnicas partem dos mesmos chunks do lab 02 e do mesmo modelo de embedding.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from advanced_retrieval.fusion import rrf
from advanced_retrieval.lexical import BM25
from advanced_retrieval.query_llm import (
    MULTI_QUERY_PROMPT,
    MULTI_QUERY_PROMPT_V2,
    CachedLLM,
    hyde,
    multi_query,
)
from rag_do_zero.documents import chunk_document, load_corpus
from rag_do_zero.embeddings import SentenceTransformerEmbedder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
K = 5
CANDIDATES = 20  # quantos candidatos o reranker reordena


def load_questions(name: str) -> list[dict]:
    path = ROOT / "datasets" / "golden" / name
    items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [i for i in items if i["answerable"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--bge", action="store_true")
    args = parser.parse_args()

    from sentence_transformers import CrossEncoder

    embedder = SentenceTransformerEmbedder()
    chunks = [c for d in load_corpus(ROOT / "datasets" / "corpus") for c in chunk_document(d)]
    M = embedder.embed_documents([c.text for c in chunks])
    bm25 = BM25([c.text for c in chunks])
    rerankers = {"mMiniLM": CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")}
    if args.bge:
        rerankers["bge-m3"] = CrossEncoder("BAAI/bge-reranker-v2-m3")
    llm = None if args.no_llm else CachedLLM(HERE / ".cache" / "llm.json")

    # ---- blocos básicos: cada um devolve índices de chunks, do mais ao menos relevante
    def dense(q: str, n: int = 50) -> list[int]:
        return list(np.argsort(-(M @ embedder.embed_query(q)))[:n])

    def lexical(q: str, n: int = 50) -> list[int]:
        return list(np.argsort(-np.array(bm25.scores(q)))[:n])

    def hybrid(q: str, n: int = 50) -> list[int]:
        return rrf([dense(q), lexical(q)])[:n]

    def rerank(name: str, base: Callable[[str], list[int]]) -> Callable[[str], list[int]]:
        def run(q: str) -> list[int]:
            cand = base(q)[:CANDIDATES]
            scores = rerankers[name].predict([(q, chunks[i].text) for i in cand])
            return [cand[i] for i in np.argsort(-scores)]
        return run

    def multi(prompt: str) -> Callable[[str], list[int]]:
        return lambda q: rrf([dense(v) for v in multi_query(llm, q, prompt)])

    def hyde_search(q: str) -> list[int]:
        # média do vetor da pergunta com o da "resposta hipotética" (embeddada como passage)
        v = embedder.embed_query(q) + embedder.embed_documents([hyde(llm, q)])[0]
        return list(np.argsort(-(M @ (v / np.linalg.norm(v))))[:50])

    techniques: dict[str, Callable[[str], list[int]]] = {
        "denso (baseline)": dense,
        "BM25": lexical,
        "híbrido (RRF)": hybrid,
        "denso + rerank": rerank("mMiniLM", dense),
        "híbrido + rerank": rerank("mMiniLM", hybrid),
    }
    if args.bge:
        techniques["híbrido + rerank BGE"] = rerank("bge-m3", hybrid)
    if llm:
        techniques["multi-query (prompt v1)"] = multi(MULTI_QUERY_PROMPT)
        techniques["multi-query (prompt v2)"] = multi(MULTI_QUERY_PROMPT_V2)
        techniques["HyDE"] = hyde_search

    sets = {"golden": load_questions("qa.jsonl"), "lexical": load_questions("qa_lexical.jsonl")}
    rows = []
    for name, fn in techniques.items():
        row = {"técnica": name}
        t0 = time.perf_counter()
        n_q = 0
        for set_name, items in sets.items():
            ranks = []
            for item in items:
                top = fn(item["question"])[:K]
                rank = next((pos for pos, i in enumerate(top, 1)
                             if any(chunks[i].doc_id == e["doc"]
                                    and e["article"] in chunks[i].metadata["article_ids"].split(",")
                                    for e in item["expected"])), None)
                ranks.append(rank)
            n_q += len(items)
            row[f"{set_name} hit@1"] = sum(r == 1 for r in ranks) / len(ranks)
            row[f"{set_name} hit@5"] = sum(r is not None for r in ranks) / len(ranks)
            row[f"{set_name} MRR@5"] = float(np.mean([1 / r if r else 0 for r in ranks]))
        row["ms/consulta"] = (time.perf_counter() - t0) / n_q * 1000
        rows.append(row)
        print(f"{name:22s} golden: hit@1={row['golden hit@1']:6.1%} hit@5={row['golden hit@5']:6.1%} "
              f"MRR={row['golden MRR@5']:.3f} | lexical: hit@1={row['lexical hit@1']:6.1%} "
              f"hit@5={row['lexical hit@5']:6.1%} MRR={row['lexical MRR@5']:.3f} | {row['ms/consulta']:7.0f} ms")
    if llm and llm.calls:
        print(f"({llm.calls} chamadas novas ao LLM; as próximas execuções usam o cache)")

    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    plot(rows)


def plot(rows: list[dict]) -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.titlelocation": "left", "axes.titleweight": "bold"})
    names = [r["técnica"] for r in rows][::-1]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(names) + 1.6))
    series = [("golden MRR@5", "perguntas do golden set (33)", "#257de0", 0.2),
              ("lexical MRR@5", "consultas lexicais (12)", "#f47230", -0.2)]
    for key, label, color, off in series:
        vals = [r[key] for r in rows][::-1]
        ax.barh(y + off, vals, height=0.36, color=color, label=label)
        for yi, v in zip(y + off, vals):
            ax.text(v + 0.01, yi, f"{v:.2f}".replace(".", ","), va="center", fontsize=8.5, color="#333")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("MRR@5 (1,0 = artigo certo sempre em 1º lugar)")
    ax.set_title("Recuperação avançada: MRR@5 por técnica")
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2, fontsize=9)
    for path in (ROOT / "docs" / "assets" / "img" / "m06-tecnicas.png", HERE / "outputs" / "m06-tecnicas.png"):
        fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
