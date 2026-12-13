# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Lab 01 — Embeddings Playground
#
# Experimentos curtos para construir intuição sobre embeddings (módulo 2).
# Rode célula a célula no VS Code/Jupyter (`# %%` marca uma célula) ou inteiro:
#
# ```bash
# uv run python playground.py            # roda tudo e salva as figuras
# uv run python playground.py --compare  # inclui a comparação com modelos maiores (baixa ~2,5 GB)
# ```
#
# Experimentos:
#
# 1. Similaridade entre frases (heatmap)
# 2. Cosseno, produto escalar e L2 com vetores normalizados
# 3. O efeito dos prefixos `query:` / `passage:` do E5
# 4. Calibração: qual score significa "relevante"?
# 5. Projeção 2D
# 6. Truncamento pela janela do modelo
# 7. Comparação de modelos

# %%
import sys
import time
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from data import DISTRACTORS, QUERY_PASSAGE_PAIRS, SENTENCES_BY_TOPIC
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = HERE / "outputs"
DOCS_IMG = HERE.parents[1] / "docs" / "assets" / "img"
OUT.mkdir(exist_ok=True)

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "font.size": 10})


def save(fig, name: str, docs: bool = False) -> None:
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    if docs:  # as figuras do material são geradas por este lab
        fig.savefig(DOCS_IMG / name, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"→ {OUT / name}")


MODEL_NAME = "intfloat/multilingual-e5-small"
t0 = time.perf_counter()
model = SentenceTransformer(MODEL_NAME)
print(f"{MODEL_NAME}: {model.get_embedding_dimension()} dimensões, "
      f"janela de {model.max_seq_length} tokens, carregado em {time.perf_counter() - t0:.1f}s")

# %% [markdown]
# ## 1. Similaridade entre frases
#
# Embeddamos 24 frases de 4 temas e calculamos a similaridade de cosseno de todos
# contra todos. Como os vetores são normalizados, isso é só `E @ E.T`.

# %%
topics = list(SENTENCES_BY_TOPIC)
sentences = [s for t in topics for s in SENTENCES_BY_TOPIC[t]]
labels = [t for t in topics for _ in SENTENCES_BY_TOPIC[t]]

E = model.encode(["passage: " + s for s in sentences], normalize_embeddings=True)
S = E @ E.T
print("shape dos embeddings:", E.shape)

fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(S, cmap="Blues", vmin=S.min(), vmax=1)
n = len(SENTENCES_BY_TOPIC[topics[0]])
ticks = [i * n + n / 2 - 0.5 for i in range(len(topics))]
ax.set_xticks(ticks, topics, rotation=20)
ax.set_yticks(ticks, topics)
for i in range(1, len(topics)):
    ax.axhline(i * n - 0.5, color="white", lw=2)
    ax.axvline(i * n - 0.5, color="white", lw=2)
fig.colorbar(im, ax=ax, label="similaridade de cosseno")
ax.set_title("Similaridade de cosseno entre 24 frases")
save(fig, "m02-heatmap-similaridade.png", docs=True)

same = np.array([[a == b for b in labels] for a in labels])
off_diag = ~np.eye(len(labels), dtype=bool)
print(f"média mesmo tema:     {S[same & off_diag].mean():.3f}")
print(f"média temas distintos: {S[~same].mean():.3f}")
print("Repare: mesmo frases sem relação têm cosseno alto (~0,7+) no E5 — a escala é do modelo.")

# %% [markdown]
# ## 2. Três métricas, uma ordenação
#
# Com vetores normalizados, cosseno = produto escalar e L2² = 2 − 2·cos.

# %%
q = model.encode("query: Como retiro meu consentimento?", normalize_embeddings=True)
dot = E @ q
cos = dot / (np.linalg.norm(E, axis=1) * np.linalg.norm(q))
l2 = np.linalg.norm(E - q, axis=1)
print("normas (≈1):", np.round(np.linalg.norm(E, axis=1)[:3], 4))
print("dot == cos?      ", np.allclose(dot, cos, atol=1e-5))
print("L2² == 2 - 2cos? ", np.allclose(l2**2, 2 - 2 * cos, atol=1e-4))
print("mesma ordenação? ", (np.argsort(-dot) == np.argsort(l2)).all())
for i in np.argsort(-dot)[:3]:
    print(f"  {dot[i]:.3f}  {sentences[i]}")

# %% [markdown]
# ## 3. O efeito dos prefixos
#
# O E5 foi treinado com `query:` nas perguntas e `passage:` nos documentos.
# Medimos a **acurácia@1** (a passagem certa é a mais similar?) e o **MRR**
# com e sem os prefixos, num conjunto de 12 perguntas + distratores.

# %%
queries = [q for q, _ in QUERY_PASSAGE_PAIRS]
passages = [p for _, p in QUERY_PASSAGE_PAIRS] + DISTRACTORS


def retrieval_metrics(model, q_prefix: str, p_prefix: str) -> dict:
    Q = model.encode([q_prefix + x for x in queries], normalize_embeddings=True)
    P = model.encode([p_prefix + x for x in passages], normalize_embeddings=True)
    scores = Q @ P.T
    ranks = np.array([1 + (scores[i] > scores[i, i]).sum() for i in range(len(queries))])
    return {
        "acc@1": float((ranks == 1).mean()),
        "MRR": float((1 / ranks).mean()),
        "pos": scores[np.arange(len(queries)), np.arange(len(queries))],
        "neg": scores[~np.eye(len(queries), len(passages), dtype=bool)],
    }


variants = {
    "query:/passage: (correto)": ("query: ", "passage: "),
    "sem prefixo": ("", ""),
    "invertido (errado)": ("passage: ", "query: "),
}
results = {name: retrieval_metrics(model, *pref) for name, pref in variants.items()}
for name, r in results.items():
    print(f"{name:28s} acc@1={r['acc@1']:.2f}  MRR={r['MRR']:.3f}")
print("Com só 12 perguntas a diferença pode ser pequena — num corpus real ela aparece no recall.")

# %% [markdown]
# ## 4. Calibração: qual score significa "relevante"?
#
# Comparamos a distribuição de scores dos pares **relevantes** (pergunta, passagem certa)
# com a dos **irrelevantes**. Um limiar só funciona se as distribuições se separam —
# e o lugar do limiar depende do modelo.

# %%
r = results["query:/passage: (correto)"]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
bins = np.linspace(min(r["neg"].min(), r["pos"].min()), max(r["neg"].max(), r["pos"].max()), 30)
ax.hist(r["neg"], bins=bins, color=COLORS[1], alpha=0.75, label="pares irrelevantes", density=True)
ax.hist(r["pos"], bins=bins, color=COLORS[0], alpha=0.75, label="pares relevantes", density=True)
ax.set_xlabel(f"similaridade de cosseno ({MODEL_NAME})")
ax.set_ylabel("densidade")
ax.set_title("Scores de pares relevantes vs irrelevantes")
ax.legend(frameon=False)
save(fig, "m02-calibracao.png", docs=True)
print(f"relevantes: min {r['pos'].min():.3f} | irrelevantes: max {r['neg'].max():.3f}")

# %% [markdown]
# ## 5. Projeção 2D
#
# Reduzimos de 384 para 2 dimensões com PCA para visualizar. É uma projeção:
# distâncias em 2D são só uma sombra das distâncias reais. t-SNE e UMAP
# preservam melhor vizinhanças locais, mas distorcem distâncias globais.

# %%
from sklearn.decomposition import PCA

pca = PCA(n_components=2, random_state=0)
xy = pca.fit_transform(E)
fig, ax = plt.subplots(figsize=(7.5, 5.2))
for color, topic in zip(COLORS, topics):
    idx = [i for i, label in enumerate(labels) if label == topic]
    ax.scatter(xy[idx, 0], xy[idx, 1], s=70, color=color, label=topic, edgecolor="white", linewidth=1.5)
ax.set_xlabel(f"componente 1 ({pca.explained_variance_ratio_[0]:.0%} da variância)")
ax.set_ylabel(f"componente 2 ({pca.explained_variance_ratio_[1]:.0%} da variância)")
ax.set_title("Embeddings de frases projetados em 2D (PCA)")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
save(fig, "m02-projecao-embeddings.png", docs=True)

# %% [markdown]
# ## 6. Truncamento pela janela do modelo
#
# Tudo além de `max_seq_length` tokens é descartado **sem aviso**. Vamos provar:
# um texto longo com uma frase-chave no final.

# %%
filler = "Os prazos previstos nesta Lei serão contados em dias corridos. " * 60
key = "O titular pode revogar o consentimento a qualquer momento."
tok = model.tokenizer
print("tokens do texto de enchimento:", len(tok(filler)["input_ids"]), f"(janela: {model.max_seq_length})")

qv = model.encode("query: revogar consentimento", normalize_embeddings=True)
for name, text in [("frase-chave no início", key + " " + filler), ("frase-chave no fim", filler + " " + key)]:
    v = model.encode("passage: " + text, normalize_embeddings=True)
    print(f"{name:22s} similaridade com a pergunta = {v @ qv:.3f}")
v_filler = model.encode("passage: " + filler, normalize_embeddings=True)
print(f"{'só o enchimento':22s} similaridade com a pergunta = {v_filler @ qv:.3f}")
print("Frase-chave no fim = só enchimento: ela foi truncada e o vetor não 'sabe' que ela existe.")

# %% [markdown]
# ## 7. Comparação de modelos (opcional: `--compare`)
#
# Mesma tarefa da seção 3 com outros modelos multilíngues. Atenção ao tempo e ao
# tamanho: avaliar sempre no **seu** conjunto de dados é o que decide.

# %%
CANDIDATES = [
    # (modelo, prefixo da pergunta, prefixo da passagem)
    ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
    ("intfloat/multilingual-e5-base", "query: ", "passage: "),
    ("BAAI/bge-m3", "", ""),
]

if "--compare" in sys.argv or "ipykernel" in sys.modules:
    rows = []
    for name, qp, pp in CANDIDATES:
        t0 = time.perf_counter()
        m = model if name == MODEL_NAME else SentenceTransformer(name)
        load = time.perf_counter() - t0
        t0 = time.perf_counter()
        met = retrieval_metrics(m, qp, pp)
        rows.append((name, m.get_embedding_dimension(), m.max_seq_length,
                     met["acc@1"], met["MRR"], time.perf_counter() - t0, load))
    print(f"\n{'modelo':60s} {'dim':>5s} {'janela':>6s} {'acc@1':>6s} {'MRR':>6s} {'encode(s)':>9s}")
    for name, dim, win, acc, mrr, enc, _ in rows:
        print(f"{name:60s} {dim:5d} {win:6d} {acc:6.2f} {mrr:6.3f} {enc:9.2f}")
