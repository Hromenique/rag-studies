"""Lab 05, parte 1 — busca aproximada (ANN) medida: recall × latência × memória.

    uv run python ann_bench.py            # 100 mil vetores, ~3 min em CPU
    uv run python ann_bench.py --n 20000  # versão rápida

Por que dados sintéticos? Busca aproximada só faz diferença com muitos vetores, e o
nosso corpus tem ~150 chunks — busca exata em 150 vetores leva microssegundos.
Gerar 100 mil embeddings reais em CPU levaria muito tempo; então simulamos vetores
com estrutura parecida com a de embeddings reais: agrupados em "tópicos" (clusters),
normalizados, 384 dimensões (como o e5-small). As **tendências** (como recall e
latência reagem a cada parâmetro) são as mesmas; os números absolutos mudam com
os seus dados. Meça sempre no seu corpus antes de decidir.

Índices (todos do FAISS, a biblioteca de ANN da Meta, usada dentro de vários bancos):
- Flat: força bruta, recall 100% — é o gabarito;
- HNSW: grafo navegável em camadas (o padrão de Chroma, Qdrant, pgvector, Weaviate...);
- IVF: agrupa os vetores com k-means e só visita os ``nprobe`` grupos mais próximos;
- IVF-PQ: IVF + compressão por quantização de produto (vetor de 1536 bytes → 48 bytes).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import faiss
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DOCS_IMG = HERE.parents[1] / "docs" / "assets" / "img"
DIM, K = 384, 10


def synthetic_embeddings(n: int, n_queries: int, n_topics: int = 300, latent_dim: int = 24, seed: int = 0):
    """Vetores normalizados com estrutura parecida com a de embeddings reais.

    Embeddings de texto têm 384+ coordenadas, mas a informação vive num espaço de
    dimensão "intrínseca" bem menor. Se gerássemos ruído puro em 384 dimensões,
    todos os pontos ficariam quase equidistantes e "vizinho mais próximo" deixaria
    de fazer sentido (a maldição da dimensionalidade). Por isso: tópicos de tamanhos
    desiguais num espaço latente de ``latent_dim`` dimensões, projetados para 384.
    """
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_topics, latent_dim)) * 2.0
    weights = rng.zipf(1.5, n_topics).astype(float)
    weights /= weights.sum()
    projection = rng.standard_normal((latent_dim, DIM)) / np.sqrt(latent_dim)

    def sample(m: int) -> np.ndarray:
        topic = rng.choice(n_topics, size=m, p=weights)
        latent = centers[topic] + rng.standard_normal((m, latent_dim))
        x = latent @ projection + rng.standard_normal((m, DIM)) * 0.05
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype("float32")

    return sample(n), sample(n_queries)


def recall_at_k(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth)]))


def timed_search(index, queries: np.ndarray) -> tuple[np.ndarray, float]:
    """Latência média por consulta, uma de cada vez (como num serviço de busca)."""
    faiss.omp_set_num_threads(1)
    t0 = time.perf_counter()
    ids = np.vstack([index.search(q[None, :], K)[1] for q in queries])
    ms = (time.perf_counter() - t0) / len(queries) * 1000
    faiss.omp_set_num_threads(0)  # volta ao padrão (todos os núcleos) para construir
    return ids, ms


def index_bytes(index) -> int:
    return int(faiss.serialize_index(index).nbytes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--queries", type=int, default=500)
    args = parser.parse_args()

    xb, xq = synthetic_embeddings(args.n, args.queries)
    print(f"{args.n:,} vetores × {DIM} dims ({xb.nbytes / 2**20:.0f} MiB em float32), {args.queries} consultas")

    rows: list[dict] = []

    def record(family: str, params: str, index, build_s: float) -> None:
        ids, ms = timed_search(index, xq)
        row = {"índice": family, "parâmetros": params, "recall@10": recall_at_k(ids, truth),
               "ms/consulta": ms, "construção (s)": build_s, "MiB": index_bytes(index) / 2**20}
        rows.append(row)
        print(f"{family:7s} {params:28s} recall@10={row['recall@10']:.3f}  {ms:7.3f} ms  "
              f"build={build_s:6.1f}s  {row['MiB']:7.1f} MiB")

    # --- gabarito: busca exata (produto interno = cosseno, vetores normalizados)
    flat = faiss.IndexFlatIP(DIM)
    flat.add(xb)
    truth, flat_ms = timed_search(flat, xq)
    rows.append({"índice": "Flat", "parâmetros": "exato", "recall@10": 1.0, "ms/consulta": flat_ms,
                 "construção (s)": 0.0, "MiB": index_bytes(flat) / 2**20})
    print(f"Flat    {'exato':28s} recall@10=1.000  {flat_ms:7.3f} ms")

    # --- HNSW: M = vizinhos por nó; efConstruction = esforço na construção; efSearch = esforço na busca
    for m in (8, 32):
        hnsw = faiss.IndexHNSWFlat(DIM, m, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = 100
        t0 = time.perf_counter()
        hnsw.add(xb)
        build = time.perf_counter() - t0
        for ef in (16, 32, 64, 128, 256):
            hnsw.hnsw.efSearch = ef
            record("HNSW", f"M={m}, efSearch={ef}", hnsw, build)

    # --- IVF: nlist grupos (≈ √N a 4√N); nprobe = quantos grupos visitar
    nlist = int(4 * np.sqrt(args.n))
    quantizer = faiss.IndexFlatIP(DIM)
    ivf = faiss.IndexIVFFlat(quantizer, DIM, nlist, faiss.METRIC_INNER_PRODUCT)
    t0 = time.perf_counter()
    ivf.train(xb)
    ivf.add(xb)
    build = time.perf_counter() - t0
    for nprobe in (1, 4, 16, 64):
        ivf.nprobe = nprobe
        record("IVF", f"nlist={nlist}, nprobe={nprobe}", ivf, build)

    # --- IVF-PQ: 48 subvetores × 8 bits = 48 bytes por vetor (32× menor que float32)
    quantizer_pq = faiss.IndexFlatIP(DIM)
    ivfpq = faiss.IndexIVFPQ(quantizer_pq, DIM, nlist, 48, 8, faiss.METRIC_INNER_PRODUCT)
    # o "refine" guarda também os vetores originais, para a reordenação feita mais abaixo
    refine = faiss.IndexRefineFlat(ivfpq)
    t0 = time.perf_counter()
    refine.train(xb)
    refine.add(xb)  # adiciona no IVF-PQ e na cópia exata
    build = time.perf_counter() - t0
    for nprobe in (4, 16, 64):
        ivfpq.nprobe = nprobe
        record("IVF-PQ", f"nlist={nlist}, PQ48, nprobe={nprobe}", ivfpq, build)

    # --- PQ "perde" precisão na compressão; o remédio clássico é reordenar os candidatos
    # com os vetores originais (busca 10×K comprimidos, reordena exato). Custa a memória de volta.
    refine.k_factor = 10
    ivfpq.nprobe = 64
    record("IVF-PQ", "nprobe=64 + reordenação exata", refine, build)

    (HERE / "outputs").mkdir(exist_ok=True)
    (HERE / "outputs" / "ann_bench.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    plot(rows, args.n, flat_ms)


def plot(rows: list[dict], n: int, flat_ms: float) -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.titlelocation": "left", "axes.titleweight": "bold"})
    colors = {"HNSW M=8": "#257de0", "HNSW M=32": "#00b894", "IVF": "#f47230", "IVF-PQ": "#9b59d0"}
    fig, ax = plt.subplots(figsize=(8.5, 5))
    groups: dict[str, list[dict]] = {}
    refined = None
    for r in rows:
        if r["índice"] == "Flat":
            continue
        if "reordenação" in r["parâmetros"]:
            refined = r
            continue
        key = f"HNSW {r['parâmetros'].split(',')[0]}" if r["índice"] == "HNSW" else r["índice"]
        groups.setdefault(key, []).append(r)
    for key, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["ms/consulta"])
        ax.plot([r["ms/consulta"] for r in rs], [r["recall@10"] for r in rs], "-o", color=colors[key],
                lw=2, ms=6, mec="white", mew=1.5, label=f"{key} ({rs[0]['MiB']:.0f} MiB)")
    if refined:
        ax.plot(refined["ms/consulta"], refined["recall@10"], "*", color=colors["IVF-PQ"], ms=15, mec="white",
                label=f"IVF-PQ + reordenação exata ({refined['MiB']:.0f} MiB)")
    ax.text(0.86, 0.47, "cada ponto: um valor de efSearch (HNSW)\nou nprobe (IVF); mais à direita = mais esforço",
            transform=ax.transAxes, ha="right", fontsize=8.5, color="#555")
    ax.axvline(flat_ms, color="#888", ls="--", lw=1)
    ax.text(flat_ms, 0.80, "busca exata\n(recall 1,0) ", fontsize=8.5, color="#555", ha="right",
            transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_xlabel("latência por consulta (ms, escala log, 1 núcleo)")
    ax.set_ylabel("recall@10 (fração dos 10 vizinhos exatos encontrados)")
    ax.set_title(f"Busca aproximada: recall × latência ({n // 1000} mil vetores sintéticos, 384 dims)")
    ax.grid(color="#e6e6e6", which="both")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    for path in (DOCS_IMG / "m05-recall-latencia.png", HERE / "outputs" / "m05-recall-latencia.png"):
        fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"→ {DOCS_IMG / 'm05-recall-latencia.png'}")


if __name__ == "__main__":
    main()
