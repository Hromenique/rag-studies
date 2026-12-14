"""Lab 09 — mede cada peça do RAG agêntico no golden set.

    uv run python run.py route      # o roteador acerta a fonte? (37 chamadas)
    uv run python run.py grade      # o avaliador de trechos concorda com os rótulos? (37 chamadas)
    uv run python run.py answer     # respostas: RAG ingênuo × grafo agêntico (retomável)
    uv run python run.py judge      # juiz de correção do lab 07 nas respostas
    uv run python run.py report     # outputs/report.json
    uv run python run.py react      # agente ReAct (tool calling) em perguntas de várias partes

As decisões do LLM ficam em cache (.cache/), e cada resposta é gravada assim que
sai (outputs/answers_*.jsonl): se o Ollama cair no meio, rode de novo e ele continua.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # modelos já baixados: não consultar o Hugging Face a cada execução

from agentic_rag.decisions import (
    GRADE_PROMPT,
    ROUTE_PROMPT,
    ROUTE_PROMPT_V2,
    Grades,
    LawRoute,
    OllamaDecider,
    Route,
)
from agentic_rag.graph import Config, build_graph
from agentic_rag.sources import label, make_law_retriever, search_wikipedia

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
K = 4

CONFIGS = {
    "ingenuo": Config(route=False, grade=False, check=False),
    "agentico": Config(),
}

# perguntas de várias partes para o agente ReAct
REACT_QUESTIONS = [
    ("Qual prazo é maior: o que um órgão público tem para responder a um pedido de informação pela LAI "
     "ou o que uma empresa tem para entregar a cópia completa dos dados pessoais pela LGPD?"),
    ("Qual é a pena para quem invade o computador de outra pessoa? E a LGPD prevê alguma sanção "
     "para a empresa que tem os dados vazados?"),
    "O que é habeas data e qual lei garante a qualquer pessoa o acesso a informações públicas?",
]


def golden() -> list[dict]:
    path = ROOT / "datasets" / "golden" / "qa.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def is_relevant(doc, item: dict) -> bool:
    ids = doc.metadata.get("article_ids", "").split(",")
    return any(doc.metadata.get("doc_id") == e["doc"] and e["article"] in ids for e in item["expected"])


def cmd_route() -> None:
    decide = OllamaDecider()
    rows = []
    for item in golden():
        expected = "leis" if item["answerable"] else "web"
        v1 = decide(ROUTE_PROMPT.format(question=item["question"]), Route)
        v2 = decide(ROUTE_PROMPT_V2.format(question=item["question"]), LawRoute)
        rows.append({"id": item["id"], "esperado": expected, "rota": v1.fonte, "justificativa": v1.justificativa,
                     "rota_v2": v2.fonte, "justificativa_v2": v2.justificativa})
        print(f"{expected:>4}  v1={v1.fonte:<4}{'✔' if v1.fonte == expected else '✘'}  "
              f"v2={v2.fonte:<4}{'✔' if v2.fonte == expected else '✘'}  {item['question'][:60]}", flush=True)
    save("route.json", rows)
    for k in ("rota", "rota_v2"):
        print(f"acerto {k}: {statistics.mean(r[k] == r['esperado'] for r in rows):.0%}")
    print(f"({decide.calls} chamadas novas)")


def cmd_grade() -> None:
    decide = OllamaDecider()
    retriever = make_law_retriever(K)
    rows = []
    for item in golden():
        docs = retriever.invoke(item["question"])
        snippets = "\n\n".join(f"[{i}] ({label(d)}) {d.page_content[:700]}" for i, d in enumerate(docs, 1))
        out = decide(GRADE_PROMPT.format(question=item["question"], snippets=snippets), Grades)
        verdict = {g.trecho: g.relevante for g in out.avaliacoes}
        for i, d in enumerate(docs, 1):
            rows.append({"id": item["id"], "answerable": item["answerable"], "rank": i,
                         "rotulo": is_relevant(d, item), "juiz": verdict.get(i, False)})
        print(f"{item['id']:<28} rótulo={[int(r['rotulo']) for r in rows[-K:]]} "
              f"avaliador={[int(r['juiz']) for r in rows[-K:]]}", flush=True)
    save("grade.json", rows)
    print(json.dumps(grade_metrics(rows), ensure_ascii=False, indent=1))


def grade_metrics(rows: list[dict]) -> dict:
    tp = sum(r["rotulo"] and r["juiz"] for r in rows)
    fp = sum(not r["rotulo"] and r["juiz"] for r in rows)
    fn = sum(r["rotulo"] and not r["juiz"] for r in rows)
    by_q: dict[str, list[dict]] = {}
    for r in rows:
        by_q.setdefault(r["id"], []).append(r)
    unans = [q for q in by_q.values() if not q[0]["answerable"]]
    ans_with_hit = [q for q in by_q.values() if q[0]["answerable"] and any(r["rotulo"] for r in q)]
    return {
        "trechos avaliados": len(rows),
        "relevantes pelo rótulo": tp + fn,
        "precisão (aprovados que eram relevantes)": tp / (tp + fp) if tp + fp else None,
        "recall (relevantes que foram aprovados)": tp / (tp + fn) if tp + fn else None,
        "perguntas fora do corpus com tudo reprovado": sum(not any(r["juiz"] for r in q) for q in unans) / len(unans),
        "perguntas com trecho certo e tudo reprovado (iria à web à toa)":
            sum(not any(r["juiz"] for r in q) for q in ans_with_hit) / len(ans_with_hit),
    }


def cmd_answer() -> None:
    from rag_langchain.chain import make_chat_model

    retriever, llm, decide = make_law_retriever(K), make_chat_model(), OllamaDecider()
    for name, config in CONFIGS.items():
        graph = build_graph(retriever, search_wikipedia, llm, decide, config)
        path = OUT / f"answers_{name}.jsonl"
        done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.exists() else set()
        for n, item in enumerate(golden(), 1):
            if item["id"] in done:
                continue
            t0 = time.perf_counter()
            out = graph.invoke({"question": item["question"]})
            row = {
                "id": item["id"], "answerable": item["answerable"], "answer": out["answer"],
                "route": out.get("route"), "used_web": bool(out.get("used_web")),
                "web_query": out.get("web_query"), "check": out.get("check"),
                "llm_calls": out["llm_calls"], "seconds": round(time.perf_counter() - t0, 1),
                "sources": [label(d) for d in out["docs"]], "trace": out["trace"],
            }
            OUT.mkdir(exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{name} {n}/37] {row['seconds']:>5.0f} s  {row['llm_calls']} chamadas  "
                  f"web={row['used_web']!s:<5} {item['question'][:60]}", flush=True)


def load_answers(name: str) -> dict[str, dict]:
    path = OUT / f"answers_{name}.jsonl"
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def lab07_judge():
    # reaproveita o juiz de correção do lab 07 (mesmo prompt, mesmo modelo, mesmo cache)
    sys.path.insert(0, str(ROOT / "labs" / "07-avaliacao"))
    from rag_eval.judge import Judge

    return Judge(HERE / ".cache" / "judge.json")


def cmd_judge() -> None:
    judge = lab07_judge()
    items = {i["id"]: i for i in golden() if i["answerable"]}
    for name in CONFIGS:
        for qid, row in load_answers(name).items():
            if qid in items:
                c = judge.correctness(items[qid]["question"], items[qid]["reference_answer"], row["answer"])
                print(f"[{name}] nota={c.get('nota')}  {qid}", flush=True)


def cmd_report() -> None:
    sys.path.insert(0, str(ROOT / "labs" / "07-avaliacao"))
    from rag_eval.metrics import is_refusal

    judge = lab07_judge()
    items = {i["id"]: i for i in golden()}
    report: dict = {}
    if (OUT / "route.json").exists():
        rows = json.loads((OUT / "route.json").read_text())
        report["roteador"] = {
            f"prompt {v}": {
                "acerto": statistics.mean(r[k] == r["esperado"] for r in rows),
                "leis → web (erro caro: perde a resposta)": sum(r["esperado"] == "leis" and r[k] == "web" for r in rows),
                "web → leis (erro barato: a avaliação dos trechos ainda pode salvar)":
                    sum(r["esperado"] == "web" and r[k] == "leis" for r in rows),
            }
            for v, k in (("v1", "rota"), ("v2", "rota_v2"))
        }
    if (OUT / "grade.json").exists():
        report["avaliador_de_trechos"] = grade_metrics(json.loads((OUT / "grade.json").read_text()))
    for name in CONFIGS:
        ans = load_answers(name)
        if not ans:
            continue
        a = [r for r in ans.values() if r["answerable"]]
        u = [r for r in ans.values() if not r["answerable"]]
        notes = [judge.correctness(items[r["id"]]["question"], items[r["id"]]["reference_answer"], r["answer"]).get("nota")
                 for r in a]
        notes = [n for n in notes if n is not None]
        report[name] = {
            "perguntas": len(ans),
            "correção média (0–2, com resposta no corpus)": statistics.mean(notes) if notes else None,
            "corretas (nota 2)": sum(n == 2 for n in notes) / len(notes) if notes else None,
            "recusa indevida (com resposta no corpus)": statistics.mean(is_refusal(r["answer"]) for r in a),
            "foi à web (com resposta no corpus)": statistics.mean(r["used_web"] for r in a),
            "fora do corpus: respondeu pela web": statistics.mean(r["used_web"] and not is_refusal(r["answer"]) for r in u),
            "fora do corpus: recusou": statistics.mean(is_refusal(r["answer"]) for r in u),
            "chamadas de LLM por pergunta": statistics.mean(r["llm_calls"] for r in ans.values()),
            "segundos por pergunta": statistics.mean(r["seconds"] for r in ans.values()),
        }
    save("report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1))


def cmd_react() -> None:
    from agentic_rag.react import build_agent
    from langchain_core.messages import AIMessage, ToolMessage

    agent = build_agent(make_law_retriever(K))
    traces = []
    for q in REACT_QUESTIONS:
        t0 = time.perf_counter()
        out = agent.invoke({"messages": [("user", q)]})
        calls = [{"ferramenta": c["name"], "args": c["args"]}
                 for m in out["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]
        trace = {"pergunta": q, "chamadas": calls, "resposta": out["messages"][-1].content,
                 "turnos_do_modelo": sum(isinstance(m, AIMessage) for m in out["messages"]),
                 "resultados_de_ferramenta": sum(isinstance(m, ToolMessage) for m in out["messages"]),
                 "segundos": round(time.perf_counter() - t0)}
        traces.append(trace)
        print(f"\n### {q}\n" + "\n".join(f"  · {c['ferramenta']}({c['args']})" for c in calls)
              + f"\n\n{trace['resposta']}\n({trace['segundos']} s)", flush=True)
    save("react.json", traces)


def save(name: str, data) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


COMMANDS = {"route": cmd_route, "grade": cmd_grade, "answer": cmd_answer, "judge": cmd_judge,
            "report": cmd_report, "react": cmd_react}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in COMMANDS:
        sys.exit(f"uso: python run.py {{{'|'.join(COMMANDS)}}}")
    COMMANDS[cmd]()
