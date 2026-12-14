# Laboratórios

Todos os labs ficam em `labs/` e compartilham:

- **Corpus** (`datasets/corpus/`): LGPD (Lei 13.709/2018), Marco Civil da Internet (Lei 12.965/2014) e Lei de Acesso à Informação (Lei 12.527/2011). São textos reais em português, bem estruturados em artigos, e o tipo de documento sobre o qual empresas constroem RAG.
- **Golden set** (`datasets/golden/qa.jsonl`): perguntas com o(s) artigo(s) que as respondem e uma resposta de referência. É a régua para comparar técnicas entre os labs.

| Lab | Tema | Módulos | Status |
|---|---|---|---|
| [01](#lab-01-embeddings-playground) | Embeddings Playground | 2 | ✅ |
| [02](#lab-02-rag-do-zero) | RAG do zero (sem framework) | 1, 2, 7 | ✅ |
| 03 | [O mesmo RAG com LangChain](#lab-03-o-mesmo-rag-com-langchain) | 1, 3, 4 | ✅ |
| 04 | [Chunking lab](#lab-04-chunking-lab) | 4, 9 | ✅ |
| 05 | [Bancos vetoriais (Chroma × pgvector × Qdrant)](#lab-05-bancos-vetoriais) | 5 | ✅ |
| 06 | Recuperação avançada (híbrida, HyDE, rerank) | 6 | 🔜 |
| 07 | Avaliação (RAGAS, LLM-as-judge) | 9 | 🔜 |
| 08 | Chatbot RAG (LangGraph + API) | 7, 8 | 🔜 |
| 09 | RAG agêntico | 10 | 🔜 |
| 10 | GraphRAG (opcional) | 11 | 🔜 |
| 11 | RAG em Java (bônus) | 13 | 🔜 |
| 99 | Capstone | todos | 🔜 |

---

## Lab 01: Embeddings Playground

**Pasta:** `labs/01-embeddings-playground/` · **Custo:** zero (só modelos locais)

São sete experimentos curtos que transformam o módulo 2 em intuição:

1. **Heatmap de similaridade** entre 24 frases de 4 temas: os blocos na diagonal mostram que o significado vira geometria.
2. **Cosseno = produto escalar** com vetores normalizados, verificado numericamente.
3. **Prefixos `query:`/`passage:`** do E5: corretos, ausentes e invertidos, medidos em acurácia@1 e MRR.
4. **Calibração**: distribuição de scores de pares relevantes e irrelevantes. Por que não existe limiar universal.
5. **Projeção 2D** (PCA) dos embeddings.
6. **Truncamento**: prova de que o texto além da janela do modelo é ignorado.
7. **Comparação de modelos** (`--compare`): E5 small/base, MiniLM multilíngue e BGE-M3.

```bash
cd labs/01-embeddings-playground
uv run python playground.py
uv run python playground.py --compare   # baixa ~2,5 GB de modelos
```

!!! question "Desafios"
    - Adicione um 5º tema ao `data.py` com frases propositalmente ambíguas (ex.: "manga", "banco") e veja onde caem no heatmap.
    - Escreva 5 perguntas novas, de preferência difíceis (com negação, números ou siglas), e veja em quais os modelos erram.

---

## Lab 02: RAG do zero

**Pasta:** `labs/02-rag-do-zero/` · **Custo:** zero com Ollama (o padrão)

É um RAG completo **sem framework**, em ~400 linhas legíveis:

| Arquivo | Etapa do pipeline (módulo 1) |
|---|---|
| `documents.py` | carregar o corpus + chunking por parágrafos com sobreposição + metadados de artigo |
| `embeddings.py` | embeddings locais com prefixos E5 (+ um embedder falso para testes) |
| `index.py` | "banco vetorial" numpy: busca exata por produto escalar, persistência em disco |
| `prompt.py` | prompt de RAG com documentos em XML, regras de *grounding* e citação |
| `llm.py` | clientes Ollama (padrão) e Claude atrás de uma mesma interface `LLM` |
| `pipeline.py` | indexação e consulta ligadas, com tempos e citações extraídas |
| `cli.py` | `index`, `search`, `ask`, `chat`, `eval` |

```bash
cd labs/02-rag-do-zero
uv run rag02 index                                     # ~1 min na primeira vez
uv run rag02 search "posso pedir para apagarem meus dados?"
uv run rag02 ask "posso pedir para apagarem meus dados?" --show-context
uv run rag02 eval -v                                   # hit rate@5 e MRR no golden set
uv run --group dev pytest                              # testes (sem rede)
```

### Linha de base medida

Este é o resultado de `rag02 eval` com a configuração padrão: `multilingual-e5-small`, chunks de até 1.200 caracteres com 1 parágrafo de sobreposição, 152 chunks e 33 perguntas respondíveis do golden set.

| k | Hit rate@k | MRR@k |
|---|---|---|
| 1 | 54,5% | 0,545 |
| 3 | 81,8% | 0,662 |
| 5 | 93,9% | 0,689 |
| 10 | 97,0% | 0,693 |

Na leitura: em quase metade das perguntas o trecho certo **não** é o primeiro resultado, mas aparece no top-5 em 94% delas. É por isso que se mandam vários chunks ao LLM, e é esse o espaço que o reranking (módulo 6) tenta melhorar. Os labs seguintes comparam suas técnicas contra esta tabela.

### Três falhas reais (com `gemma3:4b`)

Estas saídas aconteceram de verdade ao rodar o lab. Cada uma ilustra um ponto de falha do [módulo 1](01-anatomia-rag/index.md#14-por-que-rag-falha-os-pontos-de-falha):

| Pergunta | O que aconteceu | Diagnóstico |
|---|---|---|
| "Por quanto tempo a operadora de internet guarda os registros da minha conexão?" | O `search` trouxe o art. 13 do Marco Civil (1 ano, registros de **conexão**) em 1º lugar, mas o modelo respondeu "6 meses", copiando o art. 15 (registros de **aplicações**), que também estava no contexto. | **Falha de geração** (*não extraído*): o trecho certo estava lá e o modelo pequeno escolheu o vizinho parecido. |
| "Posso pedir para uma empresa apagar meus dados?" | O chunk com o inciso VI do art. 18 ("eliminação dos dados") ficou de fora do top-5. O art. 18 foi partido em dois chunks, e o trecho dos incisos perdeu a frase de abertura "o titular tem direito a obter…". | **Falha de recuperação** causada pelo chunking: o pedaço perdeu o contexto que dava sentido a ele. É o problema que o módulo 4 ataca (cabeçalhos de contexto, *parent-child*, Contextual Retrieval). |
| "Qual é a multa por excesso de velocidade em rodovia?" | O modelo respondeu "Não encontrou a informação nos documentos". | **Acerto**: a regra 2 do prompt converteu uma pergunta fora do corpus em uma resposta honesta. |

Repare que só o primeiro caso exige um modelo melhor. O segundo não se resolve trocando o LLM: é preciso melhorar a recuperação.

!!! question "Desafios"
    1. Rode `eval` com `-k 1`, `3`, `5` e `10`. Como o hit rate cresce com *k*? Onde está o ponto de equilíbrio entre recall e tamanho de prompt?
    2. Reindexe com `--max-chars 400` e depois com `3000`. O que acontece com o `eval`? E com a qualidade das respostas no `ask`?
    3. Troque o modelo de embedding (`export RAG_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), reindexe e compare o `eval`.
    4. Pergunte algo que **não** está no corpus (ex.: "qual a multa por excesso de velocidade?") e confira se o modelo admite que não encontrou.
    5. Remova a regra 2 do `SYSTEM_PROMPT` e repita a pergunta anterior. O que muda?
    6. Compare modelos no Ollama (`RAG_LLM_MODEL=gemma3:1b`, `gemma3:12b`, `qwen3:8b`...) na pergunta sobre registros de conexão. A partir de que tamanho o modelo passa a escolher o artigo certo?

## Lab 03: O mesmo RAG com LangChain

**Pasta:** `labs/03-rag-langchain/` · **Custo:** zero com Ollama · **Teoria:** módulos 1, 3 e 4

O pipeline do lab 02 reescrito com as peças do LangChain, para você ver o que o framework faz por você (e o que esconde):

| Lab 02 (na mão) | Lab 03 (LangChain) | Arquivo |
|---|---|---|
| `load_corpus` + `Document` próprio | loaders próprios que devolvem `langchain_core.documents.Document` (Markdown e PDF) | `loaders.py` |
| chunker por parágrafos | `RecursiveCharacterTextSplitter` + metadados de artigo e página via `start_index` | `indexing.py` |
| `SentenceTransformerEmbedder` | `HuggingFaceEmbeddings` com `encode_kwargs`/`query_encode_kwargs` (prefixos E5) | `indexing.py` |
| `VectorIndex` (numpy) | `Chroma` persistido em disco, HNSW com cosseno | `indexing.py` |
| `RAG.ask` | cadeia LCEL: `retriever → prompt → ChatOllama → StrOutputParser`, com `stream()` | `chain.py` |

```bash
uv run python datasets/scripts/download_corpus.py --pdf   # baixa também os PDFs oficiais
cd labs/03-rag-langchain
uv run rag03 index                                        # Markdown → Chroma
uv run rag03 search "quanto tempo guardam os registros de conexão?"
uv run rag03 ask "quais são os graus de sigilo e quanto tempo duram?" --stream
uv run rag03 eval -v                                      # hit rate e MRR no golden set
uv run rag03 compare-sources                              # Markdown × PDF cru × PDF limpo (~1,5 min)
uv run --group dev pytest                                 # testes com modelo e retriever falsos
```

### Resultado medido: a fonte importa

| Fonte | hit@1 | hit@5 | MRR@5 |
|---|---|---|---|
| Markdown limpo | 57,6% | 90,9% | 0,706 |
| PDF cru (`pypdf`) | 36,4% | 90,9% | 0,585 |
| PDF + limpeza de 15 linhas | 54,5% | 81,8% | 0,659 |

A discussão está no [módulo 3](03-ingestao/index.md#38-experimento-a-mesma-lei-em-tres-formatos). Com o Markdown, os números ficam próximos aos do lab 02 (54,5% / 93,9% / 0,689): o framework não melhora a recuperação, ele **padroniza** as peças.

!!! info "LCEL em uma frase"
    `prompt | llm | parser` compõe "Runnables" como um pipe do shell (ou um `Stream` do Java). Toda Runnable ganha `invoke`, `batch`, `stream` e as versões `async` sem código extra. O `chain.py` tem a cadeia completa em 10 linhas.

??? tip "Desafios"
    1. Troque o `pypdf` pelo `pymupdf4llm` (`uv add pymupdf4llm`) e rode `compare-sources`. A saída em Markdown ajuda?
    2. Troque o `Chroma` por `InMemoryVectorStore` (de `langchain_core.vectorstores`). O que muda no código? E nos resultados?
    3. Adicione um filtro de metadados ao retriever (`search_kwargs={"filter": {"doc_id": "lai"}}`) e pergunte algo da LGPD.
    4. Rode `ask` com `RAG_LLM_PROVIDER=anthropic` (se tiver créditos) e compare a resposta com a do `gemma3:4b`: só muda uma linha em `make_chat_model`.

## Lab 04: Chunking lab

**Pasta:** `labs/04-chunking-lab/` · **Custo:** zero, sem LLM · **Teoria:** módulo 4

Sete estratégias de chunking, mesmo modelo de embedding, mesmo golden set:

```bash
cd labs/04-chunking-lab
uv run python run.py                                   # todas (~2 min em CPU)
uv run python run.py --only por-artigo,artigo+contexto # só algumas
uv run --group dev pytest
```

| Arquivo | O que tem |
|---|---|
| `chunking_lab/strategies.py` | fixo, recursivo (LangChain), semântico, por artigo, artigo + cabeçalho de contexto, parent-child |
| `run.py` | indexa com cada estratégia, mede hit@1/@5, MRR@5, tokens por chunk, **artigos por chunk**, tokens entregues ao LLM; gera a figura |

Resultado medido e discussão: [módulo 4, seção 4.4](04-chunking/index.md#44-experimento-sete-estrategias-no-mesmo-golden-set). Em resumo: o cabeçalho de contexto sobe o hit@1 da divisão por artigo de 39% para 52%; o recursivo tem o melhor MRR, mas cobre 2 artigos por chunk, o que infla a métrica; o semântico foi o pior neste corpus.

??? tip "Desafios"
    1. **Contextual Retrieval com Ollama.** Escreva uma estratégia que, para cada chunk do `by_article`, pede ao `gemma3:4b` um contexto de 1 a 2 frases (prompt na seção 4.3 do módulo) e o prefixa ao chunk. Salve os contextos em cache (é lento em CPU). Ganha do cabeçalho determinístico?
    2. **Conserte a métrica.** Faça uma versão do hit rate que só conta acerto se o chunk tiver no máximo 1 artigo além do esperado, ou que divida o acerto pelo número de artigos do chunk. A ordem das estratégias muda?
    3. Varie o tamanho do recursivo (300, 600, 1200, 2000 caracteres) e faça o gráfico de MRR × tamanho.
    4. Rode o semântico com percentis 70, 85 e 95. Existe um valor que o salva?

## Lab 05: Bancos vetoriais

**Pasta:** `labs/05-vector-dbs/` · **Custo:** zero · **Teoria:** módulo 5 · **Requer:** Docker para a parte 2

**Parte 1: ANN medido** (sem Docker). FAISS com Flat, HNSW, IVF e IVF-PQ em 100 mil vetores sintéticos:

```bash
cd labs/05-vector-dbs
uv run python ann_bench.py            # ~2 min
uv run python ann_bench.py --n 20000  # versão rápida
```

**Parte 2: o mesmo corpus em três bancos.** Chroma (embutido), pgvector e Qdrant (containers):

```bash
docker compose up -d                  # Postgres 17 + pgvector 1.0, Qdrant 1.20 (~1 GB de imagens)
uv run python compare_stores.py       # indexa, compara com a busca exata, filtros, pós-filtro
uv run --group dev pytest             # os testes de banco são pulados se os containers não estiverem de pé
docker compose down -v                # para e apaga os dados
```

Saída medida (resumida):

```text
2) Golden set (35 perguntas): concordância do top-5 com a busca exata e latência
   numpy (exato)  concordância=100.0%   latência mediana=  0.02 ms
   Chroma         concordância=100.0%   latência mediana=  1.59 ms
   pgvector       concordância=100.0%   latência mediana=  0.63 ms
   Qdrant         concordância=100.0%   latência mediana=  2.25 ms

4) A armadilha do pós-filtro (pgvector)
   ef_search=10, iterative_scan=off          → pediu 10, voltaram 0
   ef_search=10, iterative_scan=strict_order → pediu 10, voltaram 10
```

Repare que com 152 vetores o numpy é o mais rápido: os bancos pagam rede, serialização e planejamento de consulta. Banco vetorial é para escala, persistência e filtros, não para velocidade em corpus pequeno.

O Qdrant tem um painel web em `http://localhost:6333/dashboard` (na sandbox, publique a porta com `sbx port publish`).

??? tip "Desafios"
    1. No `ann_bench.py`, acrescente HNSW com `M=16` e `efConstruction` 40, 100 e 400. Quanto o `efConstruction` muda a curva?
    2. Gere os dados com `latent_dim=200` (quase ruído) e rode de novo. O que acontece com o recall de todos os índices? Por quê?
    3. No `psql` (`docker compose exec postgres psql -U rag`), rode `EXPLAIN ANALYZE` de uma busca com e sem o índice HNSW (`DROP INDEX`). Com 152 linhas, qual o planner escolhe?
    4. Implemente um quarto adaptador, por exemplo LanceDB ou Elasticsearch, seguindo a interface `VectorStore` de `stores.py`.

