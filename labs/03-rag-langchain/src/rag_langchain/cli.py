"""Linha de comando do lab 03.

    uv run rag03 index [--source markdown|pdf|pdf-limpo]   # indexa no Chroma
    uv run rag03 search "pergunta"                           # só recuperação
    uv run rag03 ask "pergunta"                              # cadeia LCEL completa
    uv run rag03 eval [--source ...]                         # hit rate@k e MRR no golden set
    uv run rag03 compare-sources                             # markdown × pdf × pdf-limpo (módulo 3)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = LAB_DIR.parents[1]
CORPUS_DIR = REPO_ROOT / "datasets" / "corpus"
RAW_DIR = REPO_ROOT / "datasets" / "raw"
GOLDEN_FILE = REPO_ROOT / "datasets" / "golden" / "qa.jsonl"
SOURCES = ["markdown", "pdf", "pdf-limpo"]


def persist_dir(source: str) -> Path:
    return LAB_DIR / ".cache" / f"chroma-{source}"


def load_docs(source: str):
    from .loaders import load_markdown_corpus, load_pdf_corpus

    md = load_markdown_corpus(CORPUS_DIR)
    if source == "markdown":
        return md
    return load_pdf_corpus(RAW_DIR, md, clean=(source == "pdf-limpo"))


def cmd_index(args) -> None:
    from .indexing import build_vector_store, make_embeddings, split_documents

    t0 = time.perf_counter()
    docs = load_docs(args.source)
    chunks = split_documents(docs, args.chunk_size, args.chunk_overlap)
    build_vector_store(chunks, persist_dir(args.source), make_embeddings())
    sizes = [len(c.page_content) for c in chunks]
    print(f"[{args.source}] {len(docs)} documentos → {len(chunks)} chunks "
          f"(média {sum(sizes) / len(sizes):.0f} caracteres) em {time.perf_counter() - t0:.1f}s")


def _store(source: str):
    from .indexing import make_embeddings, open_vector_store

    return open_vector_store(persist_dir(source), make_embeddings())


def cmd_search(args) -> None:
    from .chain import source_label

    for i, (doc, distance) in enumerate(_store(args.source).similarity_search_with_score(args.question, k=args.k), 1):
        preview = doc.page_content.replace("\n", " ")[:150]
        print(f"[{i}] distância={distance:.3f}  {source_label(doc)}\n    {preview}...")


def cmd_ask(args) -> None:
    from .chain import build_rag_chain, make_chat_model, source_label

    chain = build_rag_chain(_store(args.source).as_retriever(search_kwargs={"k": args.k}), make_chat_model())
    t0 = time.perf_counter()
    if args.stream:
        # stream() devolve pedaços do dicionário de saída conforme ficam prontos
        result: dict = {}
        for piece in chain.stream(args.question):
            if "answer" in piece:
                print(piece["answer"], end="", flush=True)
            for key, value in piece.items():
                result[key] = result.get(key, "") + value if key == "answer" else value
        print()
    else:
        result = chain.invoke(args.question)
        print(result["answer"])
    print("\n── Contexto enviado ──")
    for i, doc in enumerate(result["docs"], 1):
        print(f"[{i}] {source_label(doc)}")
    print(f"\n({time.perf_counter() - t0:.1f}s)")


def evaluate(source: str, k: int, verbose: bool = False) -> dict:
    store = _store(source)
    items = [json.loads(x) for x in GOLDEN_FILE.read_text(encoding="utf-8").splitlines() if x.strip()]
    items = [i for i in items if i["answerable"]]
    hits, rr = 0, []
    for item in items:
        docs = store.similarity_search(item["question"], k=k)
        rank = next(
            (n for n, d in enumerate(docs, 1)
             if any(d.metadata.get("doc_id") == e["doc"] and e["article"] in d.metadata.get("article_ids", "").split(",")
                    for e in item["expected"])),
            None,
        )
        hits += rank is not None
        rr.append(1 / rank if rank else 0.0)
        if verbose:
            print(f"{('rank ' + str(rank)) if rank else 'PERDEU':>8} | {item['question']}")
    return {"source": source, "k": k, "n": len(items), "hit_rate": hits / len(items), "mrr": sum(rr) / len(items)}


def cmd_eval(args) -> None:
    r = evaluate(args.source, args.k, args.verbose)
    print(f"[{r['source']}] {r['n']} perguntas | hit rate@{r['k']} = {r['hit_rate']:.1%} | MRR@{r['k']} = {r['mrr']:.3f}")


def cmd_compare_sources(args) -> None:
    """Indexa e avalia o mesmo corpus a partir de Markdown limpo, PDF cru e PDF limpo."""
    print(f"{'fonte':10s} {'hit@1':>7s} {'hit@5':>7s} {'MRR@5':>7s}")
    for source in SOURCES:
        cmd_index(argparse.Namespace(source=source, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap))
        r1, r5 = evaluate(source, 1), evaluate(source, 5)
        print(f"{source:10s} {r1['hit_rate']:7.1%} {r5['hit_rate']:7.1%} {r5['mrr']:7.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag03", description="Lab 03 — RAG com LangChain")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_source(p):
        p.add_argument("--source", choices=SOURCES, default="markdown")

    p = sub.add_parser("index")
    add_source(p)
    p.add_argument("--chunk-size", type=int, default=1200)
    p.add_argument("--chunk-overlap", type=int, default=200)
    p.set_defaults(func=cmd_index)

    for name, func in [("search", cmd_search), ("ask", cmd_ask)]:
        p = sub.add_parser(name)
        p.add_argument("question")
        p.add_argument("-k", type=int, default=5)
        add_source(p)
        if name == "ask":
            p.add_argument("--stream", action="store_true", help="mostra a resposta conforme é gerada")
        p.set_defaults(func=func)

    p = sub.add_parser("eval")
    add_source(p)
    p.add_argument("-k", type=int, default=5)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("compare-sources")
    p.add_argument("--chunk-size", type=int, default=1200)
    p.add_argument("--chunk-overlap", type=int, default=200)
    p.set_defaults(func=cmd_compare_sources)

    args = parser.parse_args()
    args.func(args)
    sys.exit(0)


if __name__ == "__main__":
    main()
