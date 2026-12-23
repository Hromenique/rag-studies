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
| 06 | [Recuperação avançada (híbrida, HyDE, rerank)](#lab-06-recuperacao-avancada) | 6 | ✅ |
| 07 | [Avaliação (métricas, LLM-as-judge, portão de regressão)](#lab-07-avaliacao) | 9 | ✅ |
| 08 | [Chatbot RAG (LangGraph + API)](#lab-08-chatbot-rag) | 7, 8 | ✅ |
| 09 | [RAG agêntico (CRAG, Self-RAG, ReAct, MCP)](#lab-09-rag-agentico) | 10 | ✅ |
| 10 | [GraphRAG e Text-to-SQL](#lab-10-graphrag) | 11 | ✅ |
| 11 | [RAG em Java com LangChain4j (bônus)](#lab-11-rag-em-java-bonus) | 13 | ✅ |
| 99 | [Projeto final: RAG de produção](#lab-99-projeto-final) | 12 e todos | ✅ |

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

## Lab 06: Recuperação avançada

**Pasta:** `labs/06-retrieval-avancado/` · **Custo:** zero (Ollama) · **Teoria:** módulo 6

Oito técnicas, os mesmos chunks e o mesmo modelo de embedding do lab 02, avaliadas em dois conjuntos: as 33 perguntas do golden set e 12 consultas lexicais (`datasets/golden/qa_lexical.jsonl`).

```bash
cd labs/06-retrieval-avancado
uv run python run.py --no-llm     # denso, BM25, híbrido, rerank (~3 min)
uv run python run.py              # + multi-query (2 prompts) e HyDE: 1ª vez ~30 min em CPU, depois usa o cache
uv run python run.py --bge        # + reranker BGE-M3 (2,2 GB)
uv run --group dev pytest
```

| Arquivo | O que tem |
|---|---|
| `advanced_retrieval/lexical.py` | BM25 do zero com tokenização para português |
| `advanced_retrieval/fusion.py` | RRF e MMR |
| `advanced_retrieval/query_llm.py` | multi-query (prompts v1 e v2) e HyDE, com cache das respostas do LLM |
| `run.py` | técnicas, avaliação e figura |

Resultados e discussão: [módulo 6, seção 6.7](06-recuperacao-avancada/index.md#67-experimento-as-tecnicas-no-mesmo-golden-set). Em resumo: o reranker é o maior ganho (MRR 0,69 → 0,79); a busca híbrida ganha nas consultas lexicais e perde nas perguntas de cidadão; o primeiro prompt de multi-query derrubou tudo porque os exemplos de vocabulário "vazaram" para as reescritas.

??? tip "Desafios"
    1. Rode com `--bge`. O reranker maior compensa o tempo a mais?
    2. Implemente um RRF **ponderado** (peso 1,0 para o denso e 0,3 para o BM25). Ele recupera o golden set sem perder o lexical?
    3. **Roteamento**: se a pergunta tem número de artigo ou sigla (regex), use o híbrido; senão, o denso. Meça nos dois conjuntos.
    4. Troque o radical simplório do `tokenize` por um stemmer de verdade (`nltk.stem.RSLPStemmer`) e veja o efeito no BM25.
    5. Leia `.cache/llm.json` e encontre outras reescritas ruins. Escreva um prompt v3.

## Lab 07: Avaliação

**Pasta:** `labs/07-avaliacao/` · **Custo:** zero (Ollama) · **Teoria:** módulo 9

Avalia o RAG do lab 02 em três camadas: recuperação (hit@k, MRR, precisão@k, nDCG), checagens determinísticas (recusa, citações) e LLM-as-judge (correção com referência, fidelidade por afirmação). Inclui a **meta-avaliação** do juiz e um **portão de regressão** para CI.

```bash
cd labs/07-avaliacao
uv run python run.py retrieval    # segundos
uv run python run.py generate     # respostas do RAG (~36 s cada em CPU; cache em outputs/)
uv run python run.py judge        # juiz de correção e fidelidade (~1 h em CPU; cache)
uv run python run.py meta         # o juiz acerta casos de nota conhecida?
uv run python run.py report       # outputs/report.json
uv run python run.py gate         # sai com código 1 se alguma métrica cair abaixo de thresholds.json
uv run python run.py all          # tudo em sequência
uv run --group dev pytest
```

Para trocar o juiz: `RAG_JUDGE_MODEL=gemma3:12b uv run python run.py judge`. Numa máquina com pouca memória, veja o aviso sobre o Ollama em [Como estudar](como-estudar.md).

```text
ok     recuperação/hit_rate@5                    0.939 (mínimo 0.9)
ok     recuperação/mrr@5                         0.689 (mínimo 0.65)
ok     determinísticas/recusa_correta            1.000 (mínimo 0.75)
ok     determinísticas/precisão_das_citações     0.622 (mínimo 0.4)
ok     juiz/correção_média (0–2)                 1.576 (mínimo 1.0)
```

Resultados e discussão: [módulo 9, seção 9.7](09-avaliacao/index.md#97-resultados-do-lab-07). O achado principal: o juiz de correção é confiável (meta-avaliação de 88–100%), e o de fidelidade, com um modelo de 4B, aprova quase tudo (0,99), inclusive afirmações que o contexto contradiz.

??? tip "Desafios"
    1. Escreva a meta-avaliação da **fidelidade**: pegue respostas, troque um fato por um falso e confira se o juiz marca a afirmação como não sustentada.
    2. Rode o juiz com um modelo maior (`gemma3:12b`, se couber na memória) e compare as duas meta-avaliações.
    3. Corrija o prompt de geração do lab 02 para o modelo nunca escrever a frase de recusa **e** uma resposta, e veja a "recusa indevida" ir a zero.
    4. Troque o RAG avaliado pelo "denso + rerank" do lab 06 e rode o portão: a precisão das citações sobe?
    5. Rode o exemplo do RAGAS do módulo 9 e compare a fidelidade dele com a do lab.

## Lab 08: Chatbot RAG

**Pasta:** `labs/08-chatbot-rag/` · **Custo:** zero (Ollama) · **Teoria:** módulos 7 e 8

Um chatbot com memória por conversa, sobre o índice Chroma do lab 03: grafo LangGraph `condense → retrieve → generate`, API FastAPI com streaming (SSE) e uma página web.

```bash
cd labs/08-chatbot-rag
uv run chatbot                    # http://localhost:8000
uv run --group dev pytest         # grafo e API com modelo e retriever falsos
```

Na sandbox Docker, suba com `HOST=0.0.0.0 uv run chatbot` e publique a porta com `sbx port publish <sandbox> 8000:8000`.

A página mostra, para cada resposta, a **pergunta usada na busca** (depois da reescrita) e as **fontes**, e destaca as citações `[n]`. Para ver a memória do servidor: `curl localhost:8000/api/threads/<id>`.

??? tip "Desafios"
    1. Converse em três turnos ("posso pedir para apagar meus dados?", "e em quanto tempo?", "e se for um órgão público?") e observe a pergunta reescrita em cada um.
    2. Adicione uma **aresta condicional**: se a mensagem for agradecimento ou cumprimento, vá direto para uma resposta curta, sem buscar.
    3. Troque o `InMemorySaver` pelo checkpointer de SQLite (`langgraph-checkpoint-sqlite`) e reinicie o servidor no meio de uma conversa.
    4. Ponha o reranker do lab 06 entre `retrieve` e `generate` (busque 20, reordene, mande 4).
    5. Implemente o resumo móvel do histórico (módulo 8, seção 8.3) quando a conversa passar de 6 trocas.

## Lab 09: RAG agêntico

**Pasta:** `labs/09-rag-agentico/` · **Custo:** zero (Ollama + Wikipédia) · **Teoria:** módulo 10

Três formas de dar autonomia ao RAG, sobre o índice Chroma do lab 03:

- um **grafo LangGraph** com roteamento (Adaptive RAG), avaliação dos trechos com busca na web como plano B (CRAG) e checagem da resposta (Self-RAG), com decisões por saída estruturada no `gemma3:4b`;
- um **agente ReAct** com tool calling (`create_agent`), que escolhe entre buscar nas leis e na Wikipédia, com o `qwen3:4b-instruct`;
- um **servidor MCP** que expõe a busca nas leis a qualquer cliente (Claude Code, IDEs, outros agentes).

```bash
cd labs/09-rag-agentico
ollama pull qwen3:4b-instruct                      # só para o agente ReAct (tool calling)
uv run rag09 ask "Qual é a pena para quem invade o computador de outra pessoa?"
uv run rag09 ask "..." --no-route --no-grade --no-check   # o mesmo grafo com as decisões desligadas
uv run rag09 agent "Qual prazo é maior: o da LAI ou o da LGPD para a cópia dos dados?"
uv run python -m agentic_rag.mcp_server            # servidor MCP (stdio)
uv run --group dev pytest                          # grafo e MCP com modelo, busca e decisões falsos
```

A medição completa (`run.py route | grade | answer | judge | report | react`) leva algumas horas em CPU; tudo fica em cache e as respostas são gravadas uma a uma, então dá para interromper e continuar.

| Arquivo | O que tem |
|---|---|
| `src/agentic_rag/graph.py` | o grafo, com cada decisão ligável e desligável (`Config`) |
| `src/agentic_rag/decisions.py` | prompts e schemas das decisões; cliente Ollama com `format=` e cache |
| `src/agentic_rag/sources.py` | busca nas leis e na Wikipédia (com refinamento dos parágrafos) |
| `src/agentic_rag/react.py` | ferramentas e agente ReAct |
| `src/agentic_rag/mcp_server.py` | servidor MCP (SDK Python 2.x) |
| `run.py` | medição de cada decisão no golden set |

**Resultados** (`gemma3:4b`, 37 perguntas; detalhes no [módulo 10](10-rag-agentico/index.md#105-o-experimento-do-lab-09)):

| | Ingênuo | Agêntico |
|---|---|---|
| Correção média (0–2) | 1,33 | 1,24 |
| Recusa indevida | 12% | 6% |
| Fora do corpus respondidas | 0 de 4 | 4 de 4 (nenhuma confiável) |
| Chamadas de LLM por pergunta | 1 | 4,6 |

O roteador passou de 73% para 95% de acerto ao trocar "leis ou web?" por "qual lei?". O avaliador de trechos aprovou 86% dos trechos relevantes, mas com precisão de 31%, e nunca reprovou todos os trechos de uma pergunta fora do corpus. O agente ReAct com modelo de 4B deixou de chamar as ferramentas em 2 das 3 perguntas.

??? tip "Desafios"
    1. Registre o servidor MCP no Claude Code (`claude mcp add`, ver módulo 10) e faça perguntas sobre a LGPD.
    2. Troque o avaliador de trechos por um **reranker** (lab 06) com limiar de score: é mais barato e mais estável?
    3. Implemente o caso **ambíguo** do CRAG: se só 1 de 4 trechos for relevante, junte esse trecho com o resultado da web.
    4. Escreva um prompt v3 para o roteador e meça em perguntas **novas** (não use as do golden set para escrevê-lo).
    5. Dê ao agente ReAct uma terceira ferramenta, o Text-to-SQL do lab 10, e pergunte "quantos artigos da LAI foram vetados?".

## Lab 10: GraphRAG

**Pasta:** `labs/10-graphrag/` · **Custo:** zero · **Teoria:** módulo 11

O grafo de remissões entre artigos ("nos termos do art. 7º desta Lei"), extraído por regex, com a hierarquia lei › capítulo › seção. Mede a expansão da busca pelo grafo, extrai triplas com LLM e faz Text-to-SQL sobre os metadados dos artigos.

```bash
cd labs/10-graphrag
uv run python run.py stats      # tamanho do grafo, artigos mais citados, figura (segundos)
uv run python run.py retrieval  # denso × denso + grafo, golden set e perguntas multi-hop (~1 min)
uv run python run.py triples    # triplas com LLM em 4 artigos (Ollama)
uv run python run.py sql        # Text-to-SQL em 4 perguntas (Ollama; banco somente leitura)
uv run --group dev pytest
```

Resultados e discussão: [módulo 11, seção 11.4](11-alem-do-texto/index.md#114-o-experimento-do-lab-10-o-grafo-que-as-leis-ja-tem). Em resumo: 58% dos artigos não têm remissão nenhuma. Com o mesmo número de trechos, a expansão pelo grafo leva o "contexto completo" das perguntas multi-hop de 44% para 67% (5 trechos) e de 67% para 89% (8 trechos), e custa 3 pontos no golden set.

??? tip "Desafios"
    1. Implemente o **roteamento**: expanda pelo grafo só quando um classificador (LLM ou regra) disser que a pergunta tem várias partes. Meça nos dois conjuntos.
    2. Exporte o grafo para o Neo4j (`docker run neo4j`) e escreva em Cypher a consulta "artigos a até 2 remissões do art. 18".
    3. Calcule o *Personalized PageRank* (`nx.pagerank(g, personalization=...)`) a partir dos artigos da busca densa, como no HippoRAG, e use-o para ordenar a expansão.
    4. Rode `triples` em todos os artigos da LGPD e compare o grafo do LLM com o do regex: quantas arestas em comum?
    5. Acrescente ao Text-to-SQL uma pergunta que exija `JOIN` (crie uma tabela de remissões) e veja se o modelo acerta.


## Lab 11: RAG em Java (bônus)

**Pasta:** `labs/11-rag-java/` · **Custo:** zero · **Teoria:** módulo 13 · **Pré-requisitos:** JDK 21+ e Maven

O RAG do lab 02 em Java 21 com LangChain4j 1.25: o mesmo chunking (traduzido linha a linha), o mesmo `multilingual-e5-small` rodando em processo via ONNX Runtime, o mesmo prompt e o mesmo golden set. Inclui o `PgVectorEmbeddingStore` nos modos vetorial e híbrido.

```bash
cd labs/11-rag-java
mvn -q exec:java -Dexec.args="eval"            # 1ª vez baixa o modelo ONNX (~470 MB)
mvn -q exec:java -Dexec.args="ask 'Em quanto tempo a empresa precisa me entregar a cópia completa dos meus dados?'"
mvn -q test                                    # JUnit, sem rede
(cd ../05-vector-dbs && docker compose up -d postgres)
mvn -q exec:java -Dexec.args="eval --store pgvector --hybrid --golden qa_lexical"
```

| Arquivo | O que tem |
|---|---|
| `Corpus.java` | carga do corpus e chunking, iguais aos do lab 02 |
| `E5Embeddings.java` | `OnnxEmbeddingModel` + *decorator* com os prefixos `query:`/`passage:` |
| `Stores.java` | store em memória (salvo em JSON) ou pgvector (vetorial ou híbrido) |
| `Assistente.java` | o AI Service: uma interface com `@SystemMessage` |
| `Main.java` | CLI (`index`, `search`, `ask`, `eval`, `embed`) e o injetor de contexto em XML |

Resultados: [módulo 13, seção 13.3](13-ecossistema/index.md#133-langchain4j-pelo-lab-11). Em resumo: a mesma tabela do lab 02, até a terceira casa decimal (hit@5 93,9%, MRR@5 0,689), com vetores que coincidem até 10⁻⁷. A busca híbrida do pgvector exige todas as palavras da consulta, então nunca dispara nas perguntas do golden set; nas consultas lexicais, sobe o MRR@5 de 0,833 para 0,875.

??? tip "Desafios"
    1. Troque o chunking próprio por `DocumentSplitters.recursive(1200, 150)` do LangChain4j e meça no golden set.
    2. Acrescente o reranking: implemente um `ContentAggregator` que chama o cross-encoder em ONNX (exporte o modelo do lab 06 com `optimum`).
    3. Dê ao `Assistente` uma ferramenta com `@Tool` que conta artigos por lei (como o Text-to-SQL do lab 10).
    4. Reescreva o serviço com Spring AI (`ChatClient` + `QuestionAnswerAdvisor`), seguindo o módulo 13, e compare a quantidade de código.

## Lab 99: Projeto final

**Pasta:** `labs/99-capstone/` · **Custo:** zero · **Teoria:** módulo 12 · **Página:** [Projeto final](projeto-final.md)

Um RAG com as práticas de produção do módulo 12: ingestão incremental por hash de conteúdo, controle de acesso por pré-filtro, quarentena de documentos suspeitos, filtro de saída, cache semântico com escopo, traces sem PII, API HTTP e portão de regressão para CI.

```bash
cd labs/99-capstone
uv run rag99 ingest                                   # sincroniza o índice (incremental)
uv run rag99 ask "Por quanto tempo a empresa guarda currículos?" --grupos publico,interno
uv run rag99 serve                                    # API em http://localhost:8099 (POST /perguntar)
uv run python run.py eval                             # recuperação + portão (sai com 1 se regredir)
uv run --group dev pytest                             # 12 testes, sem modelos
```

Os experimentos (`run.py ingest | cache | acl | eval | injection | latency`) e seus resultados estão na [página do projeto](projeto-final.md) e no [módulo 12](12-producao/index.md).
