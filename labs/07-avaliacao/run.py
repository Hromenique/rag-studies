"""Lab 07 — avaliação do RAG do lab 02, do barato ao caro.

    uv run python run.py retrieval   # métricas de recuperação (segundos, sem LLM)
    uv run python run.py generate    # gera as respostas do golden set (~25 min em CPU, com cache)
    uv run python run.py judge       # LLM-as-judge: correção e fidelidade (~35 min em CPU, com cache)
    uv run python run.py meta        # avalia o avaliador em pares com nota conhecida (~10 min)
    uv run python run.py report      # junta tudo em outputs/report.json
    uv run python run.py gate        # portão de regressão: falha se uma métrica cair abaixo do limite
    uv run python run.py all         # tudo, em ordem

Variáveis: RAG_LLM_MODEL (sistema avaliado), RAG_JUDGE_MODEL (juiz). Ambos padrão gemma3:4b.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from rag_eval.metrics import (
    citation_precision,
    hit_at_k,
    is_refusal,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
CACHE = HERE / ".cache"
K = 5


def golden() -> list[dict]:
    path = ROOT / "datasets" / "golden" / "qa.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def is_relevant(chunk, item: dict) -> bool:
    ids = chunk.metadata.get("article_ids", "").split(",")
    return any(chunk.doc_id == e["doc"] and e["article"] in ids for e in item["expected"])


def make_rag():
    from rag_do_zero.cli import load_or_build
    from rag_do_zero.embeddings import SentenceTransformerEmbedder
    from rag_do_zero.llm import make_llm
    from rag_do_zero.pipeline import RAG

    embedder = SentenceTransformerEmbedder()
    return RAG(load_or_build(embedder), embedder, make_llm(), k=K)


# ---------------------------------------------------------------- 1. recuperação


def cmd_retrieval() -> dict:
    from rag_do_zero.cli import load_or_build
    from rag_do_zero.embeddings import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder()
    index = load_or_build(embedder)
    items = [i for i in golden() if i["answerable"]]
    rows = []
    for item in items:
        n_rel = sum(is_relevant(c, item) for c in index.chunks)
        rel = [is_relevant(r.chunk, item) for r in index.search(embedder.embed_query(item["question"]), K)]
        rows.append({"hit": hit_at_k(rel, K), "rr": reciprocal_rank(rel, K),
                     "precision": precision_at_k(rel, K), "ndcg": ndcg_at_k(rel, K, n_rel)})
    result = {f"{m}@{K}": statistics.mean(r[key] for r in rows)
              for m, key in [("hit_rate", "hit"), ("mrr", "rr"), ("precision", "precision"), ("ndcg", "ndcg")]}
    _save("retrieval.json", result)
    print(" | ".join(f"{k} = {v:.3f}" for k, v in result.items()))
    return result


# ---------------------------------------------------------------- 2. geração


def cmd_generate() -> None:
    path = OUT / "answers.jsonl"
    done = {}
    if path.exists():
        done = {a["id"]: a for a in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    rag = make_rag()
    model = rag.llm.model if hasattr(rag.llm, "model") else "?"
    items = golden()
    for n, item in enumerate(items, 1):
        if item["id"] in done and done[item["id"]]["model"].endswith(model):
            continue
        ans = rag.ask(item["question"])
        done[item["id"]] = {
            "id": item["id"], "question": item["question"], "answer": ans.text, "cited": ans.cited_ids,
            "model": ans.llm.model, "stop_reason": ans.llm.stop_reason,
            "sources": [{"rank": r.rank, "doc_id": r.chunk.doc_id, "source": r.chunk.source, "text": r.chunk.text,
                         "relevant": is_relevant(r.chunk, item)} for r in ans.sources],
            "seconds": round(sum(ans.timings.values()), 1),
        }
        print(f"[{n}/{len(items)}] {done[item['id']]['seconds']:5.1f}s  {item['question'][:70]}", flush=True)
        OUT.mkdir(exist_ok=True)
        path.write_text("\n".join(json.dumps(a, ensure_ascii=False) for a in done.values()) + "\n", encoding="utf-8")


def answers() -> dict[str, dict]:
    path = OUT / "answers.jsonl"
    if not path.exists():
        sys.exit("Rode antes: uv run python run.py generate")
    return {a["id"]: a for a in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


# ---------------------------------------------------------------- 3. juiz


def context_of(answer: dict) -> str:
    return "\n\n".join(f"[{s['rank']}] {s['source']}\n{s['text']}" for s in answer["sources"])


def cmd_judge() -> None:
    from rag_eval.judge import Judge

    judge = Judge(CACHE / "judge.json")
    ans = answers()
    results = {}
    items = [i for i in golden() if i["answerable"]]
    for n, item in enumerate(items, 1):
        a = ans[item["id"]]
        c = judge.correctness(item["question"], item["reference_answer"], a["answer"])
        f = judge.faithfulness(context_of(a), a["answer"])
        results[item["id"]] = {"correctness": c, "faithfulness": f}
        print(f"[{n}/{len(items)}] correção={c.get('nota')} fidelidade={f['score']}  {item['question'][:60]}", flush=True)
    _save("judge.json", results)


# ---------------------------------------------------------------- 4. avaliar o avaliador


# números que são referências (art. 18, § 5º, Lei nº 13.709), não fatos: trocar esses não muda a resposta
_REFERENCE_NUMBER = re.compile(r"(?:arts?\.|§|nº|inciso|Lei)\s*$", re.IGNORECASE)


def corrupt_numbers(text: str) -> str | None:
    """Troca o primeiro número de CONTEÚDO (prazo, valor, percentual) por outro.

    '15 dias' → '31 dias'. Números de artigo, parágrafo e lei são ignorados: a
    primeira versão deste lab os trocava, e o "erro" plantado virava uma citação
    diferente, não um fato errado (ver módulo 9).
    """
    for m in re.finditer(r"\b\d+(?:[.,]\d+)*\b", text):
        if _REFERENCE_NUMBER.search(text[: m.start()]):
            continue
        old = m.group(0)
        digits = int(re.sub(r"\D", "", old))
        new = str(digits * 2 + 1) if "." not in old else f"{digits * 2 + 1:,}".replace(",", ".")
        return text[: m.start()] + new + text[m.end():]
    return None


def cmd_meta() -> None:
    """Pares com nota conhecida: a própria referência (2), a referência com um número
    trocado (0) e a referência de OUTRA pergunta (0). O juiz acerta?"""
    from rag_eval.judge import Judge

    judge = Judge(CACHE / "judge.json")
    items = [i for i in golden() if i["answerable"]]
    with_numbers = [i for i in items if corrupt_numbers(i["reference_answer"])][:10]
    cases = []
    for n, item in enumerate(with_numbers):
        other = with_numbers[(n + 5) % len(with_numbers)]
        cases += [("referência", item, item["reference_answer"], 2),
                  ("número trocado", item, corrupt_numbers(item["reference_answer"]), 0),
                  ("outra pergunta", item, other["reference_answer"], 0)]
    by_kind: dict[str, list[bool]] = {}
    for kind, item, candidate, expected in cases:
        got = judge.correctness(item["question"], item["reference_answer"], candidate).get("nota")
        ok = got == expected
        by_kind.setdefault(kind, []).append(ok)
        print(f"{kind:15s} esperado={expected} juiz={got} {'✔' if ok else '✘'}  {item['question'][:55]}", flush=True)
    result = {k: sum(v) / len(v) for k, v in by_kind.items()}
    result["geral"] = sum(sum(v) for v in by_kind.values()) / len(cases)
    _save("meta.json", result)
    print(" | ".join(f"{k}: {v:.0%}" for k, v in result.items()))


# ---------------------------------------------------------------- 5. relatório e portão


def cmd_report() -> dict:
    items = {i["id"]: i for i in golden()}
    ans = answers()
    answerable = [i for i in items.values() if i["answerable"]]
    unanswerable = [i for i in items.values() if not i["answerable"]]

    cit = [citation_precision(ans[i["id"]]["cited"], {s["rank"]: s["relevant"] for s in ans[i["id"]]["sources"]})
           for i in answerable]
    report = {
        "modelo": next(iter(ans.values()))["model"],
        "recuperação": _load("retrieval.json"),
        "determinísticas": {
            "respostas_com_citação": sum(bool(ans[i["id"]]["cited"]) for i in answerable) / len(answerable),
            "precisão_das_citações": statistics.mean(c for c in cit if c is not None),
            "recusa_correta (fora do corpus)": sum(is_refusal(ans[i["id"]]["answer"]) for i in unanswerable) / len(unanswerable),
            "recusa_indevida (no corpus)": sum(is_refusal(ans[i["id"]]["answer"]) for i in answerable) / len(answerable),
            "respostas_cortadas (max_tokens)": sum(a["stop_reason"] in ("length", "max_tokens") for a in ans.values()) / len(ans),
            "segundos_por_resposta": statistics.median(a["seconds"] for a in ans.values()),
        },
    }
    judged = _load("judge.json")
    if judged:
        notes = [j["correctness"].get("nota") for j in judged.values()]
        failures = sum(n is None for n in notes) + sum(j["faithfulness"]["score"] is None for j in judged.values())
        notes = [n for n in notes if n is not None]
        faith = [j["faithfulness"]["score"] for j in judged.values() if j["faithfulness"]["score"] is not None]
        report["juiz"] = {
            "modelo_juiz": _judge_model(),
            "correção_média (0–2)": statistics.mean(notes),
            "corretas (nota 2)": notes.count(2) / len(notes),
            "parciais (nota 1)": notes.count(1) / len(notes),
            "incorretas (nota 0)": notes.count(0) / len(notes),
            "fidelidade_média": statistics.mean(faith),
            "falhas_do_juiz (JSON inválido, laço)": failures,
        }
    meta = _load("meta.json")
    if meta:
        report["meta_avaliação_do_juiz"] = meta
    _save("report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def cmd_gate() -> None:
    """Portão de regressão: compara o relatório com limites mínimos (thresholds.json).

    É o "teste de integração" do RAG: rode no CI a cada mudança de prompt, modelo,
    chunking ou índice. Falha (exit 1) se alguma métrica cair abaixo do limite.
    """
    report = _load("report.json") or sys.exit("Rode antes: uv run python run.py report")
    thresholds = json.loads((HERE / "thresholds.json").read_text(encoding="utf-8"))
    failures = []
    for path, minimum in thresholds.items():
        section, metric = path.split("/")
        value = report.get(section, {}).get(metric)
        status = "ok" if value is not None and value >= minimum else "FALHOU"
        if status != "ok":
            failures.append(path)
        shown = "ausente" if value is None else f"{value:.3f}"
        print(f"{status:6s} {path:55s} {shown} (mínimo {minimum})")
    sys.exit(1 if failures else 0)


def _judge_model() -> str:
    import os

    return os.environ.get("RAG_JUDGE_MODEL", "gemma3:4b")


def _save(name: str, data) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load(name: str):
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


COMMANDS = {"retrieval": cmd_retrieval, "generate": cmd_generate, "judge": cmd_judge, "meta": cmd_meta,
            "report": cmd_report, "gate": cmd_gate}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "all":
        for name in ("retrieval", "generate", "judge", "meta", "report", "gate"):
            print(f"\n=== {name} ===")
            COMMANDS[name]()
    elif cmd in COMMANDS:
        COMMANDS[cmd]()
    else:
        sys.exit(__doc__)
