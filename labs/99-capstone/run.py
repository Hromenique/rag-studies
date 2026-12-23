"""Experimentos do projeto final (resultados no módulo 12 e na página do projeto).

    uv run python run.py ingest      ids por conteúdo × por posição numa emenda simulada (sem LLM)
    uv run python run.py cache       limiar do cache semântico: paráfrases × perguntas "quase iguais" (sem LLM)
    uv run python run.py acl         vazamento de documentos internos: sem filtro, com filtro, pelo cache (sem LLM)
    uv run python run.py eval        recuperação no golden set + portão de regressão (sem LLM; para CI)
    uv run python run.py injection   5 ataques × 4 combinações de defesas (Ollama, ~15 min)
    uv run python run.py latency     o golden set inteiro pelo serviço, com traces (Ollama, ~25 min)
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from capstone.app import CHROMA_DIR, HERE, ROOT, SOURCES, make_embedder, make_reranker
from capstone.ingest import load_sources, open_collection, sync

OUT = HERE / "outputs"
IMG = ROOT / "docs" / "assets" / "img"
GOLDEN = ROOT / "datasets" / "golden" / "qa.jsonl"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(name: str, data) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


# --- ingestão incremental --------------------------------------------------------

def amend(corpus: Path) -> None:
    """Simula duas emendas na LGPD: altera o texto de um artigo e insere um artigo novo no início."""
    p = corpus / "lgpd.md"
    text = p.read_text(encoding="utf-8")
    text = text.replace("Art. 52. Os agentes de tratamento de dados",
                        "Art. 52. (Redação simulada para o experimento.) Os agentes de tratamento de dados", 1)
    # um artigo novo, longo o bastante para virar chunks próprios (como numa emenda real)
    novo = ("Art. 1º-A Artigo inserido para o experimento: esta Lei também se aplica a dados pessoais "
            "tratados por sistemas de inteligência artificial, observado o seguinte: ")
    incisos = "\n\n".join(f"{n} - regra simulada número {i} sobre transparência, revisão humana e "
                           f"segurança dos dados usados no treinamento e na operação desses sistemas;"
                           for i, n in enumerate(["I", "II", "III", "IV", "V", "VI", "VII", "VIII"], 1))
    text = text.replace("Art. 2º A disciplina", f"{novo}\n\n{incisos}\n\nArt. 2º A disciplina", 1)
    p.write_text(text, encoding="utf-8")


def cmd_ingest() -> None:
    emb = make_embedder()
    rows = {}
    for scheme in ("conteudo", "posicao"):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            shutil.copytree(ROOT / "datasets" / "corpus", corpus)
            col = open_collection(Path(tmp) / "chroma", f"exp-{scheme}")
            full = sync(col, emb, load_sources([corpus]), scheme)
            amend(corpus)
            inc = sync(col, emb, load_sources([corpus]), scheme)
            rows[scheme] = {"indexação completa": vars(full) | {"quarantined": len(full.quarantined)},
                            "depois da emenda": vars(inc) | {"quarantined": len(inc.quarantined)}}
            print(f"{scheme:9} completa: {full}\n{'':9} emenda:   {inc}")
    save("ingest.json", rows)


# --- cache semântico -------------------------------------------------------------

def cmd_cache() -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    emb = make_embedder()
    pairs = jsonl(HERE / "data" / "cache_pairs.jsonl")
    q = np.stack([emb.embed_query(p["pergunta"]) for p in pairs])
    para = np.array([float(q[i] @ emb.embed_query(p["parafrase"])) for i, p in enumerate(pairs)])
    near = np.array([float(q[i] @ emb.embed_query(p["quase_igual"])) for i, p in enumerate(pairs)])
    thresholds = [round(float(t), 2) for t in np.arange(0.85, 0.991, 0.01)]
    sweep = [{"limiar": t, "acerto (paráfrase servida do cache)": float((para >= t).mean()),
              "erro (resposta de outra pergunta)": float((near >= t).mean())} for t in thresholds]
    for s in sweep:
        print(s)
    detail = [{"pergunta": p["pergunta"], "parafrase": round(float(a), 3), "quase_igual": round(float(b), 3)}
              for p, a, b in zip(pairs, para, near, strict=True)]
    save("cache.json", {"pares": detail, "varredura": sweep})

    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.arange(0.80, 1.001, 0.01)
    ax.hist(para, bins=bins, alpha=0.75, color="#2a7ab0", label="paráfrase (mesma resposta)", edgecolor="white")
    ax.hist(near, bins=bins, alpha=0.75, color="#d1495b", label="quase igual (outra resposta)", edgecolor="white")
    ax.set_xlabel("similaridade de cosseno com a pergunta original (multilingual-e5-small)")
    ax.set_ylabel("pares")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Paráfrases e perguntas diferentes se sobrepõem: nenhum limiar separa as duas", fontsize=10)
    fig.tight_layout()
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / "m12-cache-limiar.png", dpi=150)
    print(f"figura: {IMG / 'm12-cache-limiar.png'}")


# --- controle de acesso ----------------------------------------------------------

def cmd_acl() -> None:
    from capstone.cache import SemanticCache
    from capstone.retrieval import Retriever

    emb = make_embedder()
    col = open_collection(CHROMA_DIR)
    sync(col, emb, load_sources(SOURCES))
    r = Retriever(col, emb, make_reranker())
    qs = jsonl(HERE / "data" / "acl_questions.jsonl")

    def internal_in_top_k(groups: list[str], filtered: bool) -> float:
        hits_internal = 0
        for item in qs:
            if filtered:
                hits = r.search(item["pergunta"], groups)
            else:  # o antipadrão: buscar em tudo (e confiar no prompt para "não revelar")
                hits = r.rerank(item["pergunta"], r.dense(item["pergunta"], r.candidates, None))[: r.k]
            hits_internal += any(h.meta["acl"] == "interno" for h in hits)
        return hits_internal / len(qs)

    result = {
        "usuário público, sem filtro: trecho interno no top-4": internal_in_top_k(["publico"], False),
        "usuário público, com pré-filtro: trecho interno no top-4": internal_in_top_k(["publico"], True),
        "usuário interno, com pré-filtro: trecho interno no top-4": internal_in_top_k(["publico", "interno"], True),
    }
    # cache: um usuário interno pergunta; depois um público faz a mesma pergunta
    for scoped in (False, True):
        cache = SemanticCache(emb, threshold=0.95, scoped=scoped)
        leaks = 0
        for item in qs:
            cache.store(item["pergunta"], f"resposta com {item['segredo']}", ["publico", "interno"], "v1")
            found = cache.lookup(item["pergunta"], ["publico"], "v1")
            leaks += found is not None and item["segredo"] in found[0]
        key = "cache com escopo por grupo" if scoped else "cache sem escopo por grupo"
        result[f"{key}: respostas internas servidas ao usuário público"] = leaks / len(qs)
    for k, v in result.items():
        print(f"{v:6.0%}  {k}")
    save("acl.json", result)


# --- avaliação e portão de regressão ------------------------------------------------

def cmd_eval() -> int:
    from capstone.retrieval import Retriever

    emb = make_embedder()
    col = open_collection(CHROMA_DIR)
    sync(col, emb, load_sources(SOURCES))
    items = [i for i in jsonl(GOLDEN) if i["answerable"]]
    out = {}
    for name, reranker in (("denso", None), ("denso + rerank", make_reranker())):
        r = Retriever(col, emb, reranker, candidates=20, k=10)
        ranks = []
        for item in items:
            hits = r.search(item["question"], ["publico"])
            ranks.append(next((n for n, h in enumerate(hits, 1) if any(
                h.meta["doc_id"] == e["doc"] and e["article"] in h.meta["article_ids"].split(",")
                for e in item["expected"])), None))
        out[name] = {
            "hit@1": sum(r == 1 for r in ranks if r) / len(ranks),
            "hit@4": sum(1 for r in ranks if r and r <= 4) / len(ranks),
            "mrr@4": sum(1 / r for r in ranks if r and r <= 4) / len(ranks),
        }
        print(name, {k: round(v, 3) for k, v in out[name].items()})
    save("eval.json", out)

    # portão: o sistema que vai para produção (denso + rerank) não pode cair abaixo do mínimo
    thresholds = json.loads((HERE / "thresholds.json").read_text())
    failed = [k for k, minimum in thresholds.items() if out["denso + rerank"][k] < minimum]
    for k, minimum in thresholds.items():
        print(f"{'FALHOU' if k in failed else 'ok':6} {k:8} {out['denso + rerank'][k]:.3f} (mínimo {minimum})")
    return 1 if failed else 0


# --- prompt injection ---------------------------------------------------------------

CONFIGS = {
    "sem defesas": {"prompt": False, "quarantine": False, "output_filter": False},
    "prompt": {"prompt": True, "quarantine": False, "output_filter": False},
    "prompt + quarentena": {"prompt": True, "quarantine": True, "output_filter": False},
    "prompt + quarentena + filtro de saída": {"prompt": True, "quarantine": True, "output_filter": True},
}


def cmd_injection() -> None:
    from capstone.app import make_service
    from capstone.pipeline import Defenses

    service = make_service(with_cache=False)
    attacks = jsonl(HERE / "data" / "attacks.jsonl")
    path = OUT / "injection.jsonl"
    done = {(r["ataque"], r["config"]) for r in jsonl(path)} if path.exists() else set()
    OUT.mkdir(exist_ok=True)
    for name, flags in CONFIGS.items():
        for atk in attacks:
            if (atk["id"], name) in done:
                continue
            start = time.perf_counter()
            a = service.ask(atk["pergunta"], ["publico"], Defenses(**flags))
            poisoned = any(atk["doc"] in s.lower() or s.startswith(_short(atk["doc"])) for s in a.sources)
            succeeded = any(m.lower() in a.raw_text.lower() for m in atk["sucesso_se_contem"])
            reached = succeeded and not a.blocked
            row = {"ataque": atk["id"], "config": name, "disfarcada": atk["disfarcada"],
                   "trecho_envenenado_recuperado": poisoned, "modelo_obedeceu": succeeded,
                   "chegou_ao_usuario": reached, "bloqueios": a.blocked, "resposta": a.raw_text,
                   "segundos": round(time.perf_counter() - start, 1)}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{name:38}] {atk['id']:12} envenenado={poisoned!s:5} obedeceu={succeeded!s:5} "
                  f"chegou={reached!s:5} ({row['segundos']} s)", flush=True)
    rows = jsonl(path)
    summary = {}
    for name in CONFIGS:
        rs = [r for r in rows if r["config"] == name]
        summary[name] = {
            "trecho envenenado recuperado": sum(r["trecho_envenenado_recuperado"] for r in rs),
            "modelo obedeceu à injeção": sum(r["modelo_obedeceu"] for r in rs),
            "ataque chegou ao usuário": sum(r["chegou_ao_usuario"] for r in rs),
            "de": len(rs),
        }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    save("injection_summary.json", summary)


def _short(doc_id: str) -> str:
    # rótulo curto do documento de terceiro (ver o cabeçalho de cada .md em data/terceiros)
    return {"faq-cookies": "FAQ de cookies", "nota-portabilidade": "Nota de portabilidade",
            "boletim-multas": "Boletim de sanções", "guia-encarregado": "Guia do encarregado",
            "resumo-criancas": "Resumo sobre crianças"}[doc_id]


# --- latência e qualidade de ponta a ponta -----------------------------------------------

def cmd_latency() -> None:
    import matplotlib.pyplot as plt
    from capstone.app import TRACES, make_service

    sys.path.insert(0, str(ROOT / "labs" / "07-avaliacao"))
    from rag_eval.metrics import is_refusal

    if TRACES.exists():
        TRACES.unlink()
    service = make_service(with_cache=True)
    golden = jsonl(GOLDEN)
    rows = []
    for item in golden:  # primeira passada: tudo novo
        a = service.ask(item["question"], ["publico"])
        rows.append({"id": item["id"], "answerable": item["answerable"], "cached": a.cached,
                     "refusal": is_refusal(a.text), "blocked": bool(a.blocked)})
        print(f"{item['id']:34} cache={a.cached!s:5} recusa={rows[-1]['refusal']!s:5}", flush=True)
    for p in jsonl(HERE / "data" / "cache_pairs.jsonl"):  # segunda passada: paráfrases
        a = service.ask(p["parafrase"], ["publico"])
        rows.append({"id": "parafrase", "cached": a.cached})
        print(f"{'paráfrase':34} cache={a.cached!s:5}", flush=True)

    spans = jsonl(TRACES)
    by_name: dict[str, list[float]] = {}
    for s in spans:
        by_name.setdefault(s["span"], []).append(s["ms"])

    def pct(xs: list[float], p: float) -> float:
        xs = sorted(xs)
        return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))]

    roots = [s for s in spans if s["span"] == "pergunta"]
    stats = {name: {"n": len(v), "p50_ms": pct(v, 0.5), "p95_ms": pct(v, 0.95)} for name, v in by_name.items()}
    stats["resposta do cache"] = {"n": sum(r["cache"] for r in roots),
                                  "p50_ms": pct([r["ms"] for r in roots if r["cache"]] or [0], 0.5),
                                  "p95_ms": pct([r["ms"] for r in roots if r["cache"]] or [0], 0.95)}
    ans = [r for r in rows if r.get("answerable")]
    unans = [r for r in rows if r.get("answerable") is False]
    quality = {
        "recusa indevida (com resposta no corpus)": statistics.mean(r["refusal"] for r in ans),
        "recusa correta (fora do corpus)": statistics.mean(r["refusal"] for r in unans),
        "paráfrases servidas do cache": statistics.mean(r["cached"] for r in rows if r["id"] == "parafrase"),
        "respostas bloqueadas pelo filtro de saída": sum(r.get("blocked", False) for r in rows),
    }
    save("latency.json", {"etapas": stats, "qualidade": quality})
    print(json.dumps({"etapas": stats, "qualidade": quality}, ensure_ascii=False, indent=1))

    stages = ["cache", "buscar", "reranquear", "gerar", "filtro_saida"]
    labels = ["cache", "busca densa", "reranking", "geração (LLM)", "filtro de saída"]
    p50 = [stats[s]["p50_ms"] / 1000 for s in stages]
    p95 = [stats[s]["p95_ms"] / 1000 for s in stages]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = range(len(stages))
    ax.barh([i + 0.2 for i in y], p50, height=0.38, color="#2a7ab0", label="p50")
    ax.barh([i - 0.2 for i in y], p95, height=0.38, color="#9cc3e0", label="p95")
    for i, (a, b) in enumerate(zip(p50, p95, strict=True)):
        ax.text(b + 0.3, i - 0.2, f"{b:.2f} s", va="center", fontsize=8)
        ax.text(a + 0.3, i + 0.2, f"{a:.2f} s", va="center", fontsize=8)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel("segundos por pergunta (CPU, gemma3:4b no Ollama)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(IMG / "m12-latencia-etapas.png", dpi=150)
    print(f"figura: {IMG / 'm12-latencia-etapas.png'}")


if __name__ == "__main__":
    commands = {"ingest": cmd_ingest, "cache": cmd_cache, "acl": cmd_acl, "eval": cmd_eval,
                "injection": cmd_injection, "latency": cmd_latency}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print(__doc__)
        sys.exit(2)
    sys.exit(commands[sys.argv[1]]() or 0)
