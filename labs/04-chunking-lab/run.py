"""Lab 04 — compara estratégias de chunking no golden set.

    uv run python run.py              # roda todas as estratégias, imprime a tabela e salva a figura
    uv run python run.py --only por-artigo,artigo+contexto

Para cada estratégia: indexa o corpus (busca exata, numpy), roda as 33 perguntas
respondíveis do golden set e mede hit rate@1/@5, MRR@5 e — tão importante quanto —
quantos tokens a estratégia manda ao LLM no top-5.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from chunking_lab.strategies import (
    Chunk,
    Law,
    by_article,
    fixed_size,
    parent_child,
    recursive,
    semantic,
)
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "datasets" / "corpus"
GOLDEN = ROOT / "datasets" / "golden" / "qa.jsonl"
DOCS_IMG = ROOT / "docs" / "assets" / "img"
MODEL = "intfloat/multilingual-e5-small"
K = 5


def load_laws() -> list[Law]:
    laws = []
    for path in sorted(CORPUS.glob("*.md")):
        _, header, body = path.read_text(encoding="utf-8").split("---", 2)
        short = re.search(r'short_title:\s*"?([^"\n]+)', header).group(1)
        laws.append(Law(path.stem, short, body.strip()))
    return laws


def main() -> None:
    model = SentenceTransformer(MODEL)
    tokenizer = model.tokenizer

    def embed_passages(texts: list[str]) -> np.ndarray:
        return model.encode(["passage: " + t for t in texts], normalize_embeddings=True, batch_size=32)

    strategies = {
        "fixo-500": lambda law: fixed_size(law, 500, 50),
        "fixo-1200": lambda law: fixed_size(law, 1200, 120),
        "recursivo-1200": lambda law: recursive(law, 1200, 200),
        "semântico": lambda law: semantic(law, embed_passages, percentile=85, max_chars=1500),
        "por-artigo": lambda law: by_article(law, 1200, with_context=False),
        "artigo+contexto": lambda law: by_article(law, 1200, with_context=True),
        "parent-child": lambda law: parent_child(law, child_chars=350, parent_max_chars=2500),
    }
    if "--only" in sys.argv:
        wanted = sys.argv[sys.argv.index("--only") + 1].split(",")
        strategies = {k: v for k, v in strategies.items() if k in wanted}

    laws = load_laws()
    golden = [json.loads(x) for x in GOLDEN.read_text(encoding="utf-8").splitlines() if x.strip()]
    golden = [g for g in golden if g["answerable"]]
    Q = model.encode(["query: " + g["question"] for g in golden], normalize_embeddings=True)

    def n_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    rows = []
    for name, strategy in strategies.items():
        t0 = time.perf_counter()
        chunks: list[Chunk] = [c for law in laws for c in strategy(law)]
        M = embed_passages([c.embed_text for c in chunks])
        embed_tokens = [n_tokens(c.embed_text) for c in chunks]
        truncated = sum(t > model.max_seq_length - 2 for t in embed_tokens)

        hits1 = hits5 = 0
        rr, ctx_tokens = [], []
        for qi, item in enumerate(golden):
            order = np.argsort(-(M @ Q[qi]))
            results, seen = [], set()
            for idx in order:  # parent-child: filhos do mesmo pai contam uma vez só
                key = chunks[idx].parent_id or idx
                if key in seen:
                    continue
                seen.add(key)
                results.append(chunks[idx])
                if len(results) == K:
                    break
            rank = next(
                (n for n, c in enumerate(results, 1)
                 if any(c.doc_id == e["doc"] and e["article"] in c.article_ids for e in item["expected"])),
                None,
            )
            hits1 += rank == 1
            hits5 += rank is not None
            rr.append(1 / rank if rank else 0.0)
            ctx_tokens.append(sum(n_tokens(c.llm_text) for c in results))

        n = len(golden)
        row = {
            "estratégia": name,
            "chunks": len(chunks),
            "tokens/chunk": round(float(np.mean(embed_tokens))),
            # quanto mais artigos um chunk cobre, mais fácil "acertar" — fique de olho nesta coluna
            "artigos/chunk": round(float(np.mean([len(c.article_ids) for c in chunks])), 2),
            "truncados": truncated,
            "hit@1": hits1 / n,
            "hit@5": hits5 / n,
            "MRR@5": float(np.mean(rr)),
            "tokens no contexto@5": round(float(np.mean(ctx_tokens))),
            "tempo (s)": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        print(f"{name:16s} chunks={row['chunks']:4d}  tok/chunk={row['tokens/chunk']:4d}  "
              f"hit@1={row['hit@1']:.1%}  hit@5={row['hit@5']:.1%}  MRR@5={row['MRR@5']:.3f}  "
              f"ctx@5={row['tokens no contexto@5']:5d} tok  art/chunk={row['artigos/chunk']:.2f}  truncados={truncated}")

    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    if len(rows) > 1:
        plot(rows)


def plot(rows: list[dict]) -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.titlelocation": "left", "axes.titleweight": "bold"})
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    left = {"recursivo-1200"}  # rótulos que iriam colidir com o vizinho
    for r in rows:
        ax.scatter(r["tokens no contexto@5"], r["MRR@5"], s=80, color="#257de0", edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{r['estratégia']}\nhit@5 {r['hit@5']:.0%}".replace(".", ","),
                    (r["tokens no contexto@5"], r["MRR@5"]), textcoords="offset points", fontsize=8.5,
                    xytext=(-7, 4) if r["estratégia"] in left else (7, 4),
                    ha="right" if r["estratégia"] in left else "left")
    ax.set_xlabel("tokens enviados ao LLM no top-5 (média por pergunta)")
    ax.set_ylabel("MRR@5 (quão alto vem o artigo certo)")
    ax.set_title("Chunking: qualidade da recuperação × tamanho do contexto")
    ax.grid(color="#e6e6e6")
    ax.margins(x=0.25, y=0.15)
    out = DOCS_IMG / "m04-chunking.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "outputs" / "m04-chunking.png", dpi=160, bbox_inches="tight", facecolor="white")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
