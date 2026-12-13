# 2. Embeddings: transformando significado em geometria

!!! abstract "Objetivos do módulo"
    - Entender o que é um *embedding* e por que "textos parecidos viram vetores próximos".
    - Dominar as métricas de similaridade (cosseno, produto escalar, euclidiana) e quando são equivalentes.
    - Conhecer as famílias de modelos (densos, esparsos, multi-vetor), *bi-encoders* vs *cross-encoders*.
    - Escolher um modelo de embedding com critério: idioma, domínio, dimensão, janela, custo, licença.

---

## 2.1 A ideia

Um **embedding** é uma função \( f: \text{texto} \rightarrow \mathbb{R}^d \) aprendida de forma que **textos com significado parecido sejam mapeados para pontos próximos** no espaço de *d* dimensões (tipicamente 384 a 3072).

```mermaid
flowchart LR
    T1["'Como faço para revogar<br/>meu consentimento?'"] --> M["Modelo de<br/>embedding"]
    T2["'O titular pode retirar o<br/>consentimento a qualquer momento'"] --> M
    T3["'Receita de bolo de cenoura'"] --> M
    M --> V1["[0.12, -0.03, 0.88, ...]"]
    M --> V2["[0.10, -0.01, 0.85, ...]"]
    M --> V3["[-0.71, 0.44, 0.02, ...]"]
    V1 <-.->|"próximos"| V2
    V1 <-.->|"distantes"| V3
```

Repare no exemplo: as duas primeiras frases **não compartilham quase nenhuma palavra** ("revogar" × "retirar", "meu" × "titular"), mas significam a mesma coisa. Uma busca por palavras-chave falharia; uma busca por embeddings acerta. Esse é o superpoder da **busca semântica** — e também sua fraqueza: códigos, nomes próprios e números exatos ("Art. 18, inciso IV") não são bem capturados por "significado" (voltaremos a isso na busca híbrida, módulo 6).

O lab 01 gera a figura abaixo com um modelo real: frases do mesmo tema **tendem a se agrupar** quando projetamos os vetores em 2D.

<figure markdown="span">
  ![Projeção 2D de embeddings de frases](../assets/img/m02-projecao-embeddings.png){ width="720" }
  <figcaption>Embeddings reais de 24 frases em português (E5 small), projetados de 384 para 2 dimensões com PCA. Proteção de dados, futebol e culinária formam grupos; programação se espalha. Os dois eixos explicam só ~19% da variância, então a projeção é uma sombra do espaço real: a separação completa aparece no heatmap da seção 2.3. Gerado pelo lab 01.</figcaption>
</figure>

---

## 2.2 Breve história: de contar palavras a entender frases

| Geração | Técnica | Ideia | Limitação |
|---|---|---|---|
| Anos 70–2000 | **Bag of words / TF-IDF / BM25** | vetor esparso com uma dimensão por palavra do vocabulário, pesada por frequência | sem semântica: "carro" e "automóvel" são ortogonais |
| 2013 | **word2vec / GloVe** ([Mikolov et al.](https://arxiv.org/abs/1301.3781)) | vetor denso por **palavra**, aprendido pelo contexto em que aparece | uma palavra = um vetor ("manga" fruta = "manga" da camisa) |
| 2018 | **BERT** (embeddings contextuais) | vetor por token **dependente da frase** | não foi treinado para comparar frases inteiras |
| 2019 | **Sentence-BERT** ([Reimers & Gurevych](https://arxiv.org/abs/1908.10084)) | rede siamesa treinada para que frases similares tenham vetores próximos | — base de quase tudo que se usa hoje |
| 2020+ | **Treino contrastivo em larga escala** (DPR, E5, BGE, GTE…) | milhões de pares (pergunta, passagem relevante) | — |
| 2023+ | **Embeddings a partir de LLMs** | modelos decoder grandes adaptados para gerar embeddings | maiores e mais caros, mas lideram os benchmarks |

!!! info "Aprendizado contrastivo em uma linha"
    O modelo recebe uma pergunta, a passagem que a responde (**positivo**) e várias passagens que não respondem (**negativos**), e é treinado para aproximar a pergunta do positivo e afastá-la dos negativos. Por isso, embeddings modernos são bons justamente na tarefa de RAG: **dada uma pergunta, achar a passagem que responde**.

---

## 2.3 Medindo similaridade

Dados dois vetores \( \mathbf{a}, \mathbf{b} \in \mathbb{R}^d \):

| Métrica | Fórmula | Intervalo | Interpretação |
|---|---|---|---|
| **Produto escalar** (*dot*) | \( \mathbf{a} \cdot \mathbf{b} = \sum_i a_i b_i \) | \( (-\infty, \infty) \) | alinhamento × magnitudes |
| **Similaridade de cosseno** | \( \cos\theta = \dfrac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert} \) | \( [-1, 1] \) | só o ângulo (direção), ignora magnitude |
| **Distância euclidiana (L2)** | \( \lVert \mathbf{a} - \mathbf{b} \rVert = \sqrt{\sum_i (a_i - b_i)^2} \) | \( [0, \infty) \) | distância "em linha reta"; **menor = mais similar** |

<figure markdown="span">
  ![Geometria das métricas de similaridade](../assets/img/m02-metricas.png){ width="720" }
  <figcaption>À esquerda, o cosseno olha só para o ângulo: <b>a</b> e <b>c</b> apontam na mesma direção e têm cosseno 1, embora tenham tamanhos diferentes. À direita, com vetores normalizados (no círculo unitário), as três métricas passam a ordenar os vizinhos da mesma forma. Gerado por <code>docs/assets/scripts/m02_metricas.py</code>.</figcaption>
</figure>

### O truque da normalização

Se os vetores forem **normalizados** (\( \lVert \mathbf{a} \rVert = \lVert \mathbf{b} \rVert = 1 \)):

\[
\cos\theta = \mathbf{a} \cdot \mathbf{b}
\qquad\text{e}\qquad
\lVert \mathbf{a} - \mathbf{b} \rVert^2 = 2 - 2\,(\mathbf{a} \cdot \mathbf{b})
\]

Ou seja: **as três métricas produzem a mesma ordenação**. Na prática:

- normalize os vetores na indexação e na consulta (muitos modelos já devolvem normalizados; a opção `normalize_embeddings=True` do `sentence-transformers` garante);
- use **produto escalar** no banco vetorial — é a operação mais barata (sem raiz, sem divisão).

```python
import numpy as np

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

# Busca "força bruta" (exata): uma multiplicação de matriz
# M: (n_chunks, d) já normalizada; q: (d,) normalizado
scores = M @ q                     # similaridade de cosseno com todos os chunks
top_k = np.argsort(-scores)[:5]    # índices dos 5 mais similares
```

Essas três linhas **são** um banco vetorial — sem índice, com busca exata, O(n·d) por consulta. Para alguns milhares ou dezenas de milhares de chunks, é perfeitamente adequado (é o que o lab 02 usa). Os bancos vetoriais do módulo 5 existem para quando *n* chega a milhões e precisamos de busca **aproximada** em milissegundos.

!!! warning "A escala do cosseno não é universal"
    Um cosseno de 0,8 pode ser "muito similar" em um modelo e "pouco similar" em outro: cada modelo tem sua própria distribuição de scores (os modelos E5, por exemplo, concentram quase tudo entre 0,7 e 1,0). **Nunca** use um limiar fixo copiado de um tutorial; calibre com seus dados (o lab 01 mostra como).

<figure markdown="span">
  ![Similaridade entre frases de quatro temas](../assets/img/m02-heatmap-similaridade.png){ width="560" }
  <figcaption>Similaridade de cosseno entre 24 frases de 4 temas (E5 small). Os blocos mais escuros na diagonal são frases do mesmo tema, mas repare que até frases sem relação nenhuma têm score alto: a escala é do modelo. Gerado pelo lab 01.</figcaption>
</figure>

<figure markdown="span">
  ![Distribuição de scores de pares relevantes e irrelevantes](../assets/img/m02-calibracao.png){ width="640" }
  <figcaption>Scores de pares (pergunta, passagem) relevantes e irrelevantes. Um limiar só separa os dois grupos se as distribuições não se sobrepõem, e o lugar dele depende do modelo. Gerado pelo lab 01.</figcaption>
</figure>

### Por que alta dimensão é estranha

Em centenas de dimensões, a intuição geométrica de 2D/3D falha: para pontos aleatórios, **todas as distâncias ficam parecidas** (concentração de medida). O gráfico abaixo mostra isso com vetores aleatórios:

<figure markdown="span">
  ![Concentração de distâncias em alta dimensão](../assets/img/m02-concentracao.png){ width="720" }
  <figcaption>Distribuição dos cossenos entre pares de vetores <b>aleatórios</b> para diferentes dimensões: em d=768, quase todos ficam perto de 0. Gerado por <code>docs/assets/scripts/m02_concentracao.py</code>.</figcaption>
</figure>

Duas lições práticas:

1. Embeddings úteis **não são aleatórios** — o treino concentra os textos em regiões estruturadas, e é justamente a pequena diferença entre "quase similar" e "similar" que a busca explora.
2. Índices de busca aproximada (HNSW, IVF) precisam de truques específicos porque partições ingênuas do espaço não funcionam bem em alta dimensão (módulo 5).

---

## 2.4 Bi-encoders vs cross-encoders

| | **Bi-encoder** (modelo de embedding) | **Cross-encoder** (reranker) |
|---|---|---|
| Como funciona | codifica pergunta e documento **separadamente** em vetores e compara | lê **pergunta + documento juntos** e devolve um score de relevância |
| Pré-computável | ✅ os vetores dos documentos são calculados uma vez | ❌ precisa rodar para cada par (pergunta, documento) |
| Custo por consulta | 1 embedding + busca no índice | *k* inferências do modelo |
| Precisão | boa | **melhor** (vê a interação entre as palavras) |
| Uso em RAG | **recuperação**: buscar top-50 entre milhões | **reranking**: reordenar os top-50 e ficar com top-5 |

```mermaid
flowchart LR
    Q["Pergunta"] --> BE["Bi-encoder<br/>(rápido, aproximado)"]
    BE -->|"top-50 de 1 milhão"| CE["Cross-encoder<br/>(lento, preciso)"]
    CE -->|"top-5"| LLM["LLM"]
```

Esse **funil em dois estágios** (*retrieve & rerank*) é um dos padrões mais eficazes de RAG avançado — veremos em detalhe no módulo 6.

---

## 2.5 Famílias de representação

| Família | Representação | Pontos fortes | Exemplos |
|---|---|---|---|
| **Densa** (*single-vector*) | 1 vetor denso por texto | semântica, sinônimos, paráfrases, multilíngue | E5, BGE, GTE, Qwen3-Embedding, OpenAI `text-embedding-3`, Voyage, Cohere Embed |
| **Esparsa** (léxica) | vetor do tamanho do vocabulário, quase tudo zero | termos exatos, códigos, nomes; explicável | BM25 (estatística), **SPLADE** (aprendida) |
| **Multi-vetor** (*late interaction*) | 1 vetor **por token**; score = soma das máximas similaridades | precisão próxima do cross-encoder com pré-computação | **ColBERT** ([Khattab & Zaharia, 2020](https://arxiv.org/abs/2004.12832)), ColPali (para imagens de páginas) |

!!! tip "BGE-M3: três em um"
    O modelo [BGE-M3](https://arxiv.org/abs/2402.03216) produz as três representações (densa, esparsa e multi-vetor) em uma só passada, é multilíngue (inclui português) e aceita textos de até 8.192 tokens. É uma ótima escolha open-source para estudar busca híbrida.

---

## 2.6 Detalhes que quebram sistemas em produção

### Prefixos e instruções (busca assimétrica)

Perguntas são curtas e interrogativas; passagens são longas e declarativas. Muitos modelos são treinados para tratar os dois lados de forma diferente e **exigem um prefixo**:

| Modelo | Pergunta | Documento |
|---|---|---|
| `intfloat/multilingual-e5-*` | `"query: ..."` | `"passage: ..."` |
| `BAAI/bge-*` (inglês, v1.5) | `"Represent this sentence for searching relevant passages: ..."` | sem prefixo |
| `Qwen3-Embedding`, `gte-Qwen2` | instrução descrevendo a tarefa | sem prefixo |
| Voyage / Cohere (API) | parâmetro `input_type="query"` | `input_type="document"` |

Esquecer o prefixo não gera erro — só **piora a qualidade silenciosamente**. Leia sempre o *model card*. O lab 01 mede o efeito.

### Janela máxima (truncamento)

Todo modelo de embedding tem um limite de tokens (512 é comum; alguns chegam a 8k–32k). **O texto além do limite é cortado sem aviso**: se o seu chunk tem 1.000 tokens e o modelo aceita 512, metade do chunk não está no vetor. Ajuste o tamanho do chunk (módulo 4) ao limite do modelo.

### Dimensão e custo de armazenamento

Memória bruta de um índice = \( n \times d \times \text{bytes por número} \):

| Chunks | d = 384 (float32) | d = 1024 (float32) | d = 3072 (float32) | d = 1024 (binário) |
|---|---|---|---|---|
| 100 mil | 154 MB | 410 MB | 1,2 GB | 13 MB |
| 10 milhões | 15 GB | 41 GB | 123 GB | 1,3 GB |

Daí duas técnicas importantes:

- **Matryoshka** ([Kusupati et al., 2022](https://arxiv.org/abs/2205.13147)): o modelo é treinado para que os **primeiros** *m* componentes do vetor já sejam um bom embedding. Dá para truncar 3072 → 512 com pouca perda e escolher o ponto de equilíbrio custo/qualidade.
- **Quantização**: guardar cada componente em `int8` (4× menor) ou em **1 bit** (32× menor) e usar o vetor completo só para re-ordenar os melhores candidatos. Bancos como Qdrant, Milvus, Weaviate e pgvector suportam isso (módulo 5).

### Idioma

Modelos treinados só em inglês funcionam mal em português. Para PT-BR, use modelos **multilíngues** e verifique o desempenho em português — o [MTEB](https://huggingface.co/spaces/mteb/leaderboard) tem ranking por idioma e por tarefa. Melhor ainda: avalie com **as suas** perguntas (módulo 9).

---

## 2.7 Como escolher um modelo de embedding

```mermaid
flowchart TD
    S["Começar"] --> P{"Dados podem<br/>sair da sua infra?"}
    P -->|"Não"| OS["Open-source local<br/>multilingual-e5, BGE-M3,<br/>Qwen3-Embedding, GTE"]
    P -->|"Sim"| API["API gerenciada<br/>Voyage, OpenAI, Cohere, Google"]
    OS --> L{"Português?"}
    API --> L
    L -->|"Sim"| ML["Filtrar por modelos<br/>multilíngues no MTEB"]
    ML --> E["Shortlist de 2–3 modelos"]
    L -->|"Não"| E
    E --> AV["Avaliar no SEU dataset<br/>(recall@k, MRR)"]
    AV --> C["Escolher pelo melhor<br/>custo × qualidade × latência"]
```

Critérios, em ordem de importância:

1. **Qualidade no seu domínio e idioma** — medida, não presumida. O MTEB é um bom filtro inicial, mas há modelos superajustados ao benchmark ([Muennighoff et al., 2022](https://arxiv.org/abs/2210.07316)).
2. **Janela máxima** compatível com seus chunks.
3. **Dimensão** (memória e latência do índice).
4. **Privacidade e operação**: local (você roda, sem custo por chamada, exige CPU/GPU) vs API (sem infra, custo por token, dados saem da empresa).
5. **Licença** (alguns modelos abertos têm licença não comercial).
6. **Estabilidade**: trocar de modelo exige reindexar tudo — prefira não perseguir o topo do ranking toda semana.

!!! note "E a Anthropic?"
    A Anthropic não oferece modelo de embedding próprio; a [documentação da Anthropic](https://platform.claude.com/docs/en/build-with-claude/embeddings) recomenda a **Voyage AI** como provedor. Neste material usamos modelos **open-source locais** (padrão: `intfloat/multilingual-e5-small`, 384 dimensões, rápido em CPU) para que você possa experimentar sem custo — e o lab 01 compara com modelos maiores.

### Código: gerando embeddings localmente

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-small")

docs = [
    "passage: O titular pode revogar o consentimento a qualquer momento.",
    "passage: A receita leva cenoura, ovos e farinha.",
]
query = "query: Como retiro meu consentimento?"

D = model.encode(docs, normalize_embeddings=True)   # shape (2, 384)
q = model.encode(query, normalize_embeddings=True)  # shape (384,)
print(D @ q)  # cossenos — o 1º documento deve ter o score mais alto
```

---

## 2.8 Armadilhas comuns

- **Modelos diferentes na indexação e na consulta** (ou versões diferentes do mesmo modelo).
- **Esquecer prefixos/instruções** exigidos pelo modelo.
- **Chunks maiores que a janela** do modelo de embedding (truncamento silencioso).
- **Limiar de similaridade fixo** copiado de outro modelo.
- **Avaliar só no MTEB** e não nos seus dados.
- **Esperar que embeddings resolvam busca por códigos e números exatos** — combine com busca léxica.

---

!!! lab "Na prática"
    - **[Lab 01 — Embeddings Playground](../labs.md#lab-01-embeddings-playground)**: gere embeddings, compare métricas, veja o efeito dos prefixos, projete em 2D e compare modelos.
    - **[Lab 02 — RAG do zero](../labs.md#lab-02-rag-do-zero)**: use a busca por produto escalar como "banco vetorial" de um RAG completo.

## Autoavaliação

??? question "1. Por que, com vetores normalizados, tanto faz usar cosseno, produto escalar ou distância euclidiana?"
    Porque, com norma 1, o cosseno é igual ao produto escalar, e a distância euclidiana ao quadrado é \( 2 - 2\cos\theta \), uma função decrescente do cosseno. Todas produzem a mesma ordenação dos vizinhos.

??? question "2. Qual a diferença prática entre bi-encoder e cross-encoder e como combiná-los?"
    O bi-encoder gera vetores independentes, pré-computáveis, permitindo busca rápida em milhões de documentos; o cross-encoder avalia o par (pergunta, documento) junto, sendo mais preciso e muito mais caro. Combina-se em funil: bi-encoder recupera top-50, cross-encoder re-ranqueia e seleciona top-5.

??? question "3. Seu chunk tem 1.200 tokens e o modelo de embedding aceita 512. O que acontece?"
    O texto é truncado: só os primeiros ~512 tokens influenciam o vetor. Perguntas sobre o final do chunk não vão encontrá-lo. Reduza o tamanho dos chunks ou use um modelo com janela maior.

??? question "4. Quanto ocupam 5 milhões de chunks com d=1024 em float32? E quantizados em int8?"
    5M × 1024 × 4 bytes ≈ 20,5 GB; em int8, 5M × 1024 × 1 ≈ 5,1 GB (sem contar o overhead do índice).

??? question "5. A busca semântica acerta \"como retirar meu consentimento\" mas erra \"art. 18 inciso V\". Por quê, e o que fazer?"
    Embeddings capturam significado, não correspondência exata de códigos e números. Combine com busca léxica (BM25) — busca híbrida — e/ou use metadados estruturados (número do artigo) como filtro.

## Referências

- Mikolov et al. (2013). [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781).
- Reimers & Gurevych (2019). [Sentence-BERT](https://arxiv.org/abs/1908.10084).
- Karpukhin et al. (2020). [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906).
- Khattab & Zaharia (2020). [ColBERT](https://arxiv.org/abs/2004.12832).
- Kusupati et al. (2022). [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147).
- Muennighoff et al. (2022). [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) — e o [leaderboard](https://huggingface.co/spaces/mteb/leaderboard).
- Wang et al. (2024). [Multilingual E5 Text Embeddings: A Technical Report](https://arxiv.org/abs/2402.05672).
- Chen et al. (2024). [BGE M3-Embedding](https://arxiv.org/abs/2402.03216).
- Jay Alammar. [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/).
- Sentence-Transformers. [Documentação](https://www.sbert.net/) — inclui guias de busca semântica e *retrieve & rerank*.
- Hugging Face. [Embedding quantization](https://huggingface.co/blog/embedding-quantization).
