"""Linha de comando do lab 02.

    uv run rag02 index                 # indexa datasets/corpus
    uv run rag02 search "pergunta"     # só a recuperação (sem LLM, sem custo)
    uv run rag02 ask "pergunta"        # RAG completo (LLM local via Ollama, ou Claude)
    uv run rag02 chat                  # perguntas em loop
    uv run rag02 eval                  # mede a recuperação no golden set (sem LLM)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from .embeddings import SentenceTransformerEmbedder
from .index import VectorIndex
from .pipeline import RAG, build_index

LAB_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = LAB_DIR.parents[1]
CORPUS_DIR = REPO_ROOT / "datasets" / "corpus"
GOLDEN_FILE = REPO_ROOT / "datasets" / "golden" / "qa.jsonl"
EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")


def index_dir(model_name: str) -> Path:
    return LAB_DIR / ".cache" / ("index-" + re.sub(r"[^A-Za-z0-9]+", "-", model_name))


def load_or_build(embedder, rebuild: bool = False, max_chars: int = 1200) -> VectorIndex:
    directory = index_dir(embedder.name)
    if directory.exists() and not rebuild:
        return VectorIndex.load(directory)
    t0 = time.perf_counter()
    index = build_index(CORPUS_DIR, embedder, max_chars=max_chars)
    index.save(directory)
    print(f"Indexados {len(index)} chunks em {time.perf_counter() - t0:.1f}s → {directory}", file=sys.stderr)
    return index


def print_results(results) -> None:
    for r in results:
        preview = r.chunk.text.replace("\n", " ")[:160]
        print(f"[{r.rank}] score={r.score:.3f}  {r.chunk.source}\n    {preview}...")


def cmd_index(args) -> None:
    embedder = SentenceTransformerEmbedder(EMBEDDING_MODEL)
    index = load_or_build(embedder, rebuild=True, max_chars=args.max_chars)
    sizes = [len(c.text) for c in index.chunks]
    print(f"{len(index)} chunks | {index.vectors.shape[1]} dimensões | "
          f"tamanho médio {sum(sizes) / len(sizes):.0f} caracteres (máx. {max(sizes)})")
    print(f"Janela do modelo de embedding: {embedder.max_seq_length} tokens")


def cmd_search(args) -> None:
    embedder = SentenceTransformerEmbedder(EMBEDDING_MODEL)
    index = load_or_build(embedder)
    print_results(index.search(embedder.embed_query(args.question), args.k))


def _make_rag(k: int) -> RAG:
    from .llm import make_llm

    embedder = SentenceTransformerEmbedder(EMBEDDING_MODEL)
    return RAG(load_or_build(embedder), embedder, make_llm(), k=k)


def _print_answer(answer, show_context: bool) -> None:
    if show_context:
        print("── Contexto recuperado ──")
        print_results(answer.sources)
        print()
    print("── Resposta ──")
    print(answer.text)
    print("\n── Fontes citadas ──")
    for r in answer.sources:
        if r.rank in answer.cited_ids:
            print(f"[{r.rank}] {r.chunk.source}")
    u = answer.llm
    print(f"\n({u.model} | {u.input_tokens} tokens de entrada, {u.output_tokens} de saída | "
          f"recuperação {answer.timings['retrieval_s'] * 1000:.0f} ms, "
          f"geração {answer.timings['generation_s']:.1f} s)")


def cmd_ask(args) -> None:
    _print_answer(_make_rag(args.k).ask(args.question), args.show_context)


def cmd_chat(args) -> None:
    rag = _make_rag(args.k)
    print("Pergunte sobre LGPD, Marco Civil da Internet ou Lei de Acesso à Informação. Ctrl+D para sair.")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            break
        if question:
            _print_answer(rag.ask(question), args.show_context)


def cmd_eval(args) -> None:
    """Hit rate@k e MRR: algum chunk do artigo esperado aparece entre os k recuperados?

    Mede só a RECUPERAÇÃO (não chama o LLM). Perguntas sem resposta no corpus
    (``answerable: false``) ficam de fora: elas servem para avaliar a geração.
    """
    embedder = SentenceTransformerEmbedder(EMBEDDING_MODEL)
    index = load_or_build(embedder)
    lines = GOLDEN_FILE.read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines if line.strip()]
    items = [i for i in items if i["answerable"]]
    hits, reciprocal_ranks = 0, []
    for item in items:
        results = index.search(embedder.embed_query(item["question"]), args.k)
        rank = next(
            (r.rank for r in results if any(_matches(r.chunk, e) for e in item["expected"])),
            None,
        )
        hits += rank is not None
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        if args.verbose:
            mark = f"rank {rank}" if rank else "PERDEU"
            print(f"{mark:>8} | {item['question']}")
    n = len(items)
    print(f"\nModelo: {embedder.name} | {n} perguntas | k={args.k}")
    print(f"Hit rate@{args.k}: {hits / n:.1%}")
    print(f"MRR@{args.k}:      {sum(reciprocal_ranks) / n:.3f}")


def _matches(chunk, expected: dict) -> bool:
    """O chunk pertence ao documento esperado e contém (parte do) artigo esperado?"""
    ids = chunk.metadata.get("article_ids", "").split(",")
    return chunk.doc_id == expected["doc"] and expected["article"] in ids


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag02", description="Lab 02 — RAG do zero")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="(re)indexa o corpus")
    p.add_argument("--max-chars", type=int, default=1200)
    p.set_defaults(func=cmd_index)

    for name, func, help_ in [
        ("search", cmd_search, "só recuperação"),
        ("ask", cmd_ask, "RAG completo"),
    ]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("question")
        p.add_argument("-k", type=int, default=5)
        p.add_argument("--show-context", action="store_true")
        p.set_defaults(func=func)

    p = sub.add_parser("chat", help="perguntas em loop")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--show-context", action="store_true")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("eval", help="avalia a recuperação no golden set")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
