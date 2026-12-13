# Plano de Estudos — RAG (Retrieval-Augmented Generation)

> Público: engenheiro de software sênior (Java/JS, Python básico) que está se aprofundando em IA e Agents.
> Objetivo: um material único e autossuficiente — teoria rica (diagramas, gráficos, imagens) + laboratórios executáveis —
> que cubra de "o que é um embedding" até RAG agêntico em produção, com referências curadas de fontes de renome.

---

## Decisões tomadas (2026-12-13)

- **Modelos:** LLM **local via Ollama** (padrão `gemma3:4b`), com Claude via API como opção (o plano do usuário não inclui API); embeddings open-source locais (padrão `intfloat/multilingual-e5-small`).
- **Corpus:** LGPD, Marco Civil e LAI, em texto atualizado da Câmara dos Deputados (o Planalto recusa conexões da sandbox).
- **Teoria:** site MkDocs Material dentro do repositório.
- **Java:** um lab bônus (Spring AI ou LangChain4j + pgvector) + módulo de mapeamento entre ecossistemas.

---

## 1. Análise do contexto

**Ponto de partida (ementas Alura).** Os cursos citados cobrem, em linhas gerais: LangChain básico (LCEL, prompts, chains),
carga e divisão de documentos, embeddings, vector stores (Chroma/FAISS), chatbot com memória/histórico,
e no nível avançado: retrievers avançados (multi-query, parent document, compressão contextual, reranking),
avaliação e agentes com RAG. *Obs.: o acesso a alura.com.br está bloqueado pelo firewall da sandbox;
com a liberação, confiro as ementas exatas e ajusto a matriz de cobertura (seção 5).*

**Lacunas que um curso de framework normalmente deixa** e que este material vai cobrir:
- Os *porquês* (matemática mínima de embeddings e similaridade, como funcionam índices ANN como HNSW/IVF/PQ).
- RAG **sem framework** primeiro — para entender o que o LangChain abstrai.
- **Avaliação** rigorosa (métricas de recuperação e de geração, datasets de referência, LLM-as-judge).
- **Produção**: custo, latência, cache, observabilidade, atualização de índice, controle de acesso, prompt injection.
- Técnicas recentes: Contextual Retrieval, hybrid search + RRF, late chunking, ColBERT/ColPali, GraphRAG, RAG agêntico (CRAG, Self-RAG, Adaptive RAG) com LangGraph, MCP.
- Ponte para o seu ecossistema: **LangChain4j / Spring AI (Java)** e **LangChain.js**.

**Linguagem dos labs:** Python (ecossistema de IA, LangChain/LangGraph, RAGAS). Código comentado pensando em quem vem de Java/JS,
com um apêndice "Python para devs Java" e um lab bônus em Java.

---

## 2. Formato de saída

| Parte | Formato proposto | Por quê |
|---|---|---|
| Teoria | Site **MkDocs Material** em `docs/` (Markdown + Mermaid + gráficos gerados por scripts + admonitions + busca) | Texto rico, diagramas versionados como código, navegável, roda offline (`mkdocs serve`) e pode virar PDF |
| Prática | Subprojetos em `labs/`, cada um com `uv` (pyproject), README, notebook e/ou scripts, `docker-compose` quando há banco | Reprodutível, isolado, executável passo a passo |
| Gráficos/figuras | Gerados por código (`docs/assets/scripts/`) — ex.: projeção UMAP de embeddings, curvas recall×latência do HNSW | Figuras reais, reproduzíveis, não "ilustrativas" |

Estrutura do repositório:

```
rag-studies/
├── docs/                    # teoria (MkDocs)
│   ├── index.md
│   ├── 00-fundamentos/ ... 13-ecossistema/
│   └── assets/{img,scripts}/
├── labs/
│   ├── 01-embeddings-playground/
│   ├── 02-rag-do-zero/
│   ├── ...
│   └── 99-capstone/
├── datasets/                # corpus de estudo (PT-BR) + golden set de avaliação
├── mkdocs.yml
└── README.md
```

---

## 3. Conteúdo teórico (módulos)

Cada módulo: objetivos → conceitos com diagramas → trade-offs/decisões de engenharia → armadilhas comuns → "na prática" (link para o lab) → referências → autoavaliação.

| # | Módulo | Tópicos principais |
|---|---|---|
| 0 | **Fundamentos de LLM** | tokens, janela de contexto, temperatura, alucinação, custo; RAG vs fine-tuning vs long context |
| 1 | **Anatomia do RAG** | pipeline de indexação e de consulta; RAG ingênuo → avançado → modular → agêntico |
| 2 | **Embeddings** | o que são, similaridade (cosseno/dot/L2), modelos densos vs esparsos (SPLADE) vs multi-vetor (ColBERT), MTEB, Matryoshka, multilíngue/PT-BR, custo |
| 3 | **Ingestão e parsing** | loaders, PDF/HTML/tabelas/OCR (Unstructured, Docling), limpeza, metadados |
| 4 | **Chunking** | tamanho fixo, recursivo, por estrutura (Markdown/headers), semântico, parent-child, late chunking, Contextual Retrieval (Anthropic) |
| 5 | **Bancos vetoriais** | ANN: HNSW, IVF, PQ; parâmetros e recall×latência; filtros de metadados; Chroma, FAISS, pgvector, Qdrant, Weaviate, Milvus, Pinecone, OpenSearch — tabela de decisão |
| 6 | **Recuperação avançada** | busca híbrida (BM25 + denso, RRF), MMR, multi-query, HyDE, step-back, decomposição, self-query, roteamento, reranking (cross-encoders, Cohere/BGE), compressão contextual |
| 7 | **Geração** | prompts para RAG, grounding e citações, "não sei", lost-in-the-middle, ordenação de contexto, saída estruturada |
| 8 | **RAG conversacional** | histórico, reescrita de pergunta, memória, LCEL vs LangGraph, streaming |
| 9 | **Avaliação** | recall@k, MRR, nDCG; faithfulness, answer relevancy, context precision/recall (RAGAS); LLM-as-judge; golden datasets sintéticos; LangSmith/Langfuse |
| 10 | **RAG agêntico** | tool calling, agentes ReAct, LangGraph, CRAG, Self-RAG, Adaptive RAG, multi-fonte, MCP |
| 11 | **Além do texto** | GraphRAG / knowledge graphs, RAG multimodal (ColPali, imagens/tabelas), Text-to-SQL como "retrieval" |
| 12 | **Produção** | arquitetura de referência, ingestão incremental, cache semântico, custo/latência, observabilidade, segurança (prompt injection, ACL por documento, PII), guardrails |
| 13 | **Ecossistema JVM/JS** | LangChain4j, Spring AI, LangChain.js — mapeamento de conceitos |
| A | Apêndices | Python para devs Java; glossário; cheatsheets; trilha de leitura (papers e blogs de referência) |

---

## 4. Laboratórios (subprojetos)

| Lab | Conteúdo | Módulos |
|---|---|---|
| 01 `embeddings-playground` | gerar embeddings, similaridade, visualização UMAP, comparação de modelos | 2 |
| 02 `rag-do-zero` | RAG completo **sem framework** (numpy + cliente LLM) — ~150 linhas | 1, 7 |
| 03 `rag-langchain` | o mesmo com LangChain (loaders, splitters, vector store, LCEL) — comparação lado a lado | 1, 3, 4 |
| 04 `chunking-lab` | estratégias de chunking medidas com métricas de recuperação | 4, 9 |
| 05 `vector-dbs` | Chroma × pgvector × Qdrant via docker-compose; parâmetros HNSW, filtros, benchmark recall×latência | 5 |
| 06 `retrieval-avancado` | híbrido + RRF, multi-query, HyDE, reranking — tabela de ganho por técnica | 6 |
| 07 `avaliacao` | golden dataset, RAGAS, LLM-as-judge, harness de regressão | 9 |
| 08 `chatbot-rag` | chatbot conversacional (LangGraph + API FastAPI + UI simples), streaming e citações | 7, 8 |
| 09 `rag-agentico` | CRAG / Self-RAG / roteamento com LangGraph, ferramenta de busca web | 10 |
| 10 `graphrag` *(opcional)* | grafo de conhecimento + recuperação por grafo | 11 |
| 11 `rag-java` *(bônus)* | Spring AI ou LangChain4j + pgvector | 13 |
| 99 `capstone` | projeto integrador com todas as boas práticas e avaliação contínua | todos |

Corpus: um conjunto de documentos públicos em PT-BR (ex.: documentação técnica ou legislação aberta) + um golden set de perguntas/respostas,
para que **todos os labs meçam a mesma coisa** e a evolução de qualidade fique visível.

---

## 5. Execução em fases

1. **Fundação** — esqueleto do repo, MkDocs, `uv` workspace, corpus e golden set; módulos 0–2 + labs 01–02.
2. **Núcleo** — módulos 3–5 + labs 03–05.
3. **Avançado** — módulos 6–9 + labs 06–08.
4. **Agentes e além** — módulos 10–11 + labs 09–10.
5. **Produção e ecossistema** — módulos 12–13, lab 11, capstone, apêndices, matriz de cobertura Alura × material.

Critério de pronto por fase: todo código executa na sandbox (smoke test), todo gráfico é gerado por script, toda afirmação não trivial tem referência.

---

## 6. Dependências de ambiente

- Python 3.12 via `uv` (3.14 do sistema ainda tem lacunas de wheels em libs de ML).
- Docker para pgvector/Qdrant.
- **Rede** (liberação necessária): `pypi.org`, `files.pythonhosted.org`, `huggingface.co` (+ CDN), host da API do LLM escolhido,
  Docker Hub, `www.alura.com.br` e sites de documentação para checagem de referências.
- **Ollama** com `gemma3:4b` (sem chave). Chave da Anthropic só se o usuário quiser comparar com Claude.
- Para ver o site MkDocs no host: `sbx port publish <sandbox> 8000:8000`.
