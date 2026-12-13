# 1. Anatomia de um sistema RAG

!!! abstract "Objetivos do módulo"
    - Desenhar de memória os **dois pipelines** de um RAG: indexação (offline) e consulta (online).
    - Saber o papel, as entradas/saídas e os principais *knobs* de cada componente.
    - Conhecer a evolução **RAG ingênuo → avançado → modular → agêntico** e onde cada módulo deste material se encaixa.

---

## 1.1 A ideia em uma frase

> **RAG** (*Retrieval-Augmented Generation*) = antes de pedir a resposta ao LLM, **recupere** os trechos de texto mais relevantes para a pergunta e **coloque-os no prompt**.

O termo vem de [Lewis et al. (2020)](https://arxiv.org/abs/2005.11401), em que um recuperador neural e um gerador eram treinados juntos. Na prática atual, "RAG" virou o nome de um **padrão de arquitetura**: um recuperador qualquer (busca vetorial, busca por palavras-chave, SQL, API…) + um LLM pronto, ligados por um prompt.

Para quem vem de backend, a analogia mais útil:

| Mundo web clássico | Mundo RAG |
|---|---|
| Indexar documentos no Elasticsearch | Pipeline de **indexação** (chunks + embeddings → vector store) |
| Endpoint de busca | **Retriever** |
| Template de página com os resultados | **Prompt** com os trechos recuperados |
| Renderizar a página | **LLM** gera a resposta a partir do prompt |
| Testes de integração + métricas de relevância | **Avaliação** de recuperação e de geração |

---

## 1.2 Os dois pipelines

Um sistema RAG tem duas metades com ciclos de vida diferentes: a **indexação** roda quando os documentos mudam (lote/stream, offline); a **consulta** roda a cada pergunta (online, sensível a latência).

```mermaid
flowchart LR
    subgraph IDX["Indexação (offline)"]
        direction LR
        D[("Fontes<br/>PDF, HTML, wiki,<br/>tickets, BD")] --> L["Carregar<br/>(loaders)"]
        L --> C["Limpar e<br/>dividir em chunks"]
        C --> E1["Gerar embeddings<br/>dos chunks"]
        E1 --> V[("Vector store<br/>vetores + texto<br/>+ metadados")]
    end
    subgraph QRY["Consulta (online)"]
        direction LR
        Q["Pergunta do<br/>usuário"] --> E2["Embedding<br/>da pergunta"]
        E2 --> R["Buscar top-k<br/>chunks similares"]
        V -.-> R
        R --> P["Montar prompt<br/>instruções + chunks<br/>+ pergunta"]
        P --> G["LLM gera<br/>resposta com citações"]
        G --> A["Resposta"]
    end
```

!!! warning "Regra de ouro: o mesmo modelo de embedding nos dois lados"
    O vetor da pergunta e os vetores dos chunks precisam ter sido gerados **pelo mesmo modelo** (e com o mesmo pré-processamento). Vetores de modelos diferentes vivem em espaços diferentes; comparar os dois é como comparar coordenadas GPS com CEPs. Trocar o modelo de embedding significa **reindexar tudo**.

### Indexação, passo a passo

| Etapa | Entrada → Saída | Decisões principais | Módulo |
|---|---|---|---|
| **Carregar** | arquivo/URL/BD → texto + metadados | qual parser (PDF é o terror), o que fazer com tabelas e imagens | 3 |
| **Limpar** | texto bruto → texto útil | remover cabeçalhos/rodapés, menus, boilerplate | 3 |
| **Dividir (chunking)** | documento → lista de chunks | tamanho, sobreposição, respeitar estrutura (seções, artigos) | 4 |
| **Enriquecer** | chunk → chunk + metadados/contexto | fonte, data, seção, permissões; resumo do documento | 3, 4 |
| **Embeddar** | texto → vetor de *d* dimensões | qual modelo, dimensão, idioma, custo | 2 |
| **Armazenar** | vetores → índice | qual banco, qual índice ANN, filtros | 5 |

### Consulta, passo a passo

| Etapa | Entrada → Saída | Decisões principais | Módulo |
|---|---|---|---|
| **Transformar a pergunta** (opcional) | pergunta → pergunta(s) melhor(es) | reescrita, expansão, decomposição, HyDE | 6 |
| **Recuperar** | pergunta → top-*k* chunks | *k*, busca densa vs esparsa vs híbrida, filtros | 5, 6 |
| **Re-ranquear** (opcional) | top-*k* → top-*n* mais precisos | cross-encoder, LLM como reranker | 6 |
| **Montar o prompt** | chunks + pergunta → prompt | ordem, formato, instruções de *grounding* e citação | 7 |
| **Gerar** | prompt → resposta | modelo, esforço de raciocínio, formato de saída | 7 |
| **Pós-processar** | resposta → resposta validada | checar citações, guardrails | 7, 12 |

---

## 1.3 O prompt de RAG

O "R" e o "G" se encontram no prompt. Um esqueleto mínimo e bem comportado:

```text
[system]
Você é um assistente que responde perguntas sobre a legislação brasileira de dados.
Responda APENAS com base nos documentos fornecidos.
Se a resposta não estiver nos documentos, diga que não encontrou a informação.
Cite as fontes usando o identificador entre colchetes, ex.: [3].

[user]
<documentos>
<documento id="1" fonte="LGPD, Art. 5º">...texto do chunk...</documento>
<documento id="2" fonte="LGPD, Art. 7º">...texto do chunk...</documento>
...
</documentos>

Pergunta: Quais são as bases legais para tratamento de dados pessoais?
```

Por que cada parte existe:

- **"Responda apenas com base…"** reduz o uso de conhecimento interno (que pode estar desatualizado ou errado).
- **"Se não estiver nos documentos, diga…"** dá ao modelo uma saída honesta quando a recuperação falha — sem ela, o modelo tende a "completar" com o que sabe.
- **Identificadores e citações** permitem ao usuário verificar e a você **medir** se a resposta é sustentada pelo contexto.
- **Tags XML** delimitam claramente o que é documento e o que é instrução — os modelos Claude são treinados para respeitar essa estrutura, e ela ajuda a mitigar *prompt injection* vinda dos documentos (módulo 12).

---

## 1.4 Por que RAG falha: os pontos de falha

É mais útil decorar **onde** o RAG quebra do que decorar técnicas. Cada técnica avançada existe para atacar um destes pontos ([Barnett et al., 2024 — *Seven Failure Points When Engineering a RAG System*](https://arxiv.org/abs/2401.05856)):

```mermaid
flowchart TB
    F1["1. Conteúdo ausente<br/>a resposta não está na base"] --> X
    F2["2. Recuperação perdeu o trecho certo<br/>não entrou no top-k"] --> X
    F3["3. Trecho certo cortado na montagem<br/>limite de contexto / reranking"] --> X
    F4["4. Não extraído<br/>estava no contexto mas o LLM ignorou"] --> X
    F5["5. Formato errado<br/>ignorou instruções de saída"] --> X
    F6["6. Especificidade errada<br/>vaga demais ou detalhada demais"] --> X
    F7["7. Incompleto<br/>informação espalhada em vários trechos"] --> X
    X(("Resposta<br/>ruim"))
```

| Ponto de falha | Sintoma | Onde atacar |
|---|---|---|
| Conteúdo ausente | modelo inventa ou diz "não sei" | curadoria da base; detectar e responder "não sei" |
| Recuperação perdeu o trecho | contexto irrelevante | chunking, embeddings melhores, busca híbrida, reescrita de pergunta |
| Trecho cortado | o trecho estava no top-50 mas não no top-5 | reranking, *k* maior + long context |
| Não extraído | contexto certo, resposta errada | prompt, ordem do contexto, modelo mais capaz, menos ruído |
| Formato errado | resposta não segue o pedido | saída estruturada, exemplos |
| Especificidade errada | resposta genérica | prompt, decomposição da pergunta |
| Incompleto | resposta parcial | multi-query, RAG agêntico (várias buscas) |

!!! tip "Diagnóstico: separe recuperação de geração"
    Quando uma resposta está errada, a primeira pergunta é: **o trecho certo estava no contexto?** Se não, o problema é de recuperação (métricas de recall); se sim, é de geração (fidelidade). Isso divide o espaço de busca do bug pela metade — e é exatamente como as métricas do módulo 9 são organizadas.

---

## 1.5 A evolução: ingênuo → avançado → modular → agêntico

A taxonomia de [Gao et al. (2023)](https://arxiv.org/abs/2312.10997) é a forma mais usada de organizar o campo:

```mermaid
flowchart LR
    N["<b>RAG ingênuo</b><br/>indexar → recuperar → gerar<br/>pipeline fixo, 1 busca"] --> A["<b>RAG avançado</b><br/>+ pré-recuperação (reescrita)<br/>+ pós-recuperação (rerank, compressão)<br/>+ chunking/indexação melhores"]
    A --> M["<b>RAG modular</b><br/>componentes intercambiáveis<br/>roteamento, busca híbrida,<br/>múltiplas fontes, memória"]
    M --> AG["<b>RAG agêntico</b><br/>o LLM decide quando, onde e<br/>quantas vezes buscar,<br/>avalia e corrige o próprio contexto"]
```

| Estágio | O que muda | Módulos |
|---|---|---|
| Ingênuo | o pipeline da seção 1.2, sem extras | 1–5, labs 02–03 |
| Avançado | melhora cada etapa isoladamente (chunking, híbrido, rerank, reescrita) | 4, 6, 7 |
| Modular | a arquitetura vira um grafo de componentes trocáveis | 6, 8 |
| Agêntico | o fluxo deixa de ser fixo: o modelo usa a busca como **ferramenta** | 10 |

!!! note "Não pule etapas"
    Um RAG ingênuo bem feito (bons chunks, bom modelo de embedding, bom prompt) frequentemente supera um RAG "avançado" mal medido. A ordem certa é: **ingênuo → medir → atacar o ponto de falha dominante → medir de novo**. Por isso o lab 02 é um RAG ingênuo do zero e a avaliação aparece cedo.

---

## 1.6 Frameworks: o que o LangChain faz (e não faz)

Frameworks como **LangChain**, **LlamaIndex**, **Haystack**, **LangChain4j** e **Spring AI** oferecem as peças da seção 1.2 como componentes prontos:

| Conceito | LangChain (Python) | LlamaIndex | Spring AI (Java) |
|---|---|---|---|
| Documento | `Document` | `Document` / `Node` | `Document` |
| Loader | `*Loader` (ex.: `PyPDFLoader`) | `SimpleDirectoryReader` | `DocumentReader` |
| Chunking | `RecursiveCharacterTextSplitter` | `NodeParser` | `TextSplitter` |
| Embeddings | `Embeddings` (ex.: `HuggingFaceEmbeddings`) | `BaseEmbedding` | `EmbeddingModel` |
| Vector store | `VectorStore` (ex.: `Chroma`, `PGVector`) | `VectorStoreIndex` | `VectorStore` |
| Retriever | `vectorstore.as_retriever()` | `index.as_retriever()` | `VectorStoreDocumentRetriever` |
| LLM | `ChatAnthropic` | `Anthropic` | `AnthropicChatModel` |
| Orquestração | LCEL (`prompt \| llm`) e **LangGraph** | Query engines, Workflows | `ChatClient` + Advisors |

O framework **não decide** por você tamanho de chunk, modelo de embedding, *k*, prompt ou métrica — exatamente as decisões que determinam a qualidade. Por isso fazemos primeiro **sem framework** (lab 02) e depois com LangChain (lab 03): você vai reconhecer cada abstração como algo que já escreveu à mão.

---

## 1.7 Casos de uso típicos

- **Q&A sobre documentação** (interna, de produto, jurídica, regulatória).
- **Suporte ao cliente** com base em artigos e tickets resolvidos.
- **Assistentes de código** que recuperam trechos do repositório.
- **Pesquisa e análise** sobre grandes volumes (contratos, laudos, artigos científicos).
- **Chatbots corporativos** (RH, TI, jurídico) — os exemplos dos cursos da Alura (regras de futebol, bulas, RH) são todos esse padrão.

Quando **não** usar RAG: a tarefa não depende de conhecimento externo (ex.: reescrever um texto), a base inteira cabe no contexto e é pequena (use long context + cache), ou a pergunta é analítica sobre dados estruturados (use SQL/ferramentas — "text-to-SQL" é um parente próximo do RAG, módulo 11).

---

!!! lab "Na prática"
    - **[Lab 02 — RAG do zero](../labs.md#lab-02-rag-do-zero)**: o pipeline das seções 1.2 e 1.3 em ~200 linhas de Python, sem framework, sobre a legislação brasileira de proteção de dados.

## Autoavaliação

??? question "1. Quais etapas rodam offline e quais rodam a cada pergunta?"
    Offline: carregar, limpar, dividir, enriquecer, embeddar e armazenar. A cada pergunta: (transformar a pergunta), embeddar a pergunta, recuperar, (re-ranquear), montar o prompt, gerar e pós-processar.

??? question "2. Você trocou o modelo de embedding para um mais novo e a qualidade despencou. Qual a causa mais provável?"
    Os chunks foram indexados com o modelo antigo e a pergunta está sendo embeddada com o novo — espaços vetoriais incompatíveis. É preciso reindexar a base inteira com o novo modelo.

??? question "3. O usuário reclama de uma resposta errada. Qual a primeira coisa a verificar?"
    Se o trecho que contém a resposta correta estava no contexto enviado ao LLM. Isso separa falha de recuperação de falha de geração.

??? question "4. Por que instruir o modelo a dizer \"não encontrei\"?"
    Porque, sem essa saída explícita, quando a recuperação falha o modelo tende a responder com conhecimento interno ou inventar. A instrução converte falhas de recuperação em respostas honestas e mensuráveis.

## Referências

- Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- Gao et al. (2023). [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997).
- Barnett et al. (2024). [Seven Failure Points When Engineering a Retrieval Augmented Generation System](https://arxiv.org/abs/2401.05856).
- Anthropic. [Prompt engineering: use XML tags](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/use-xml-tags) e [Long context tips](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/long-context-tips).
- LangChain. [Documentação — RAG](https://docs.langchain.com/oss/python/langchain/rag).
- Pinecone Learning Center. [Retrieval-Augmented Generation](https://www.pinecone.io/learn/retrieval-augmented-generation/).
