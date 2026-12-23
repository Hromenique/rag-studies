# 13. Ecossistema JVM e JS: RAG em Java e TypeScript

!!! abstract "Objetivos do módulo"
    - Traduzir os conceitos do material (documento, chunk, embedding, store, retriever, prompt) para LangChain4j, Spring AI e LangChain.js.
    - Ver, no lab 11, o mesmo RAG do lab 02 em Java, com os mesmos números no golden set.
    - Escolher entre LangChain4j e Spring AI pelo que cada um assume sobre a sua aplicação.
    - Conhecer as armadilhas que aparecem só fora do Python: modelos ONNX, artefatos beta, busca híbrida no Postgres.

---

## 13.1 Por que sair do Python (e quando não sair)

Os labs usam Python porque é onde a pesquisa, as bibliotecas de avaliação (RAGAS, o juiz do lab 07) e os exemplos novos aparecem primeiro. Mas um sistema de RAG em produção é, quase todo, **engenharia de software comum**: uma API, autenticação, um banco, filas de ingestão, observabilidade. Se a sua empresa roda na JVM, reescrever isso em Python só para chamar um LLM raramente compensa.

O que torna a troca viável é que as peças "de IA" são serviços ou arquivos:

| Peça | Onde roda | Linguagem importa? |
|---|---|---|
| LLM | Ollama, API da Anthropic, Bedrock, Vertex... | não: é uma chamada HTTP |
| Modelo de embedding | API, Ollama ou **em processo via ONNX** | pouco: o mesmo arquivo `.onnx` roda em Python, Java e JS |
| Banco vetorial | Postgres + pgvector, Qdrant, Elasticsearch... | não: tem driver para tudo |
| Orquestração (chunking, prompt, retriever) | na sua aplicação | é aqui que entram LangChain4j, Spring AI e LangChain.js |

Uma divisão que funciona bem: **o serviço de RAG na linguagem da casa; a avaliação e os experimentos em Python**, lendo o mesmo golden set. O lab 11 faz exatamente isso, e o seu `eval` imprime a mesma tabela que o lab 02.

## 13.2 Mapa de conceitos

| Conceito (módulo) | LangChain (Python) | LangChain4j | Spring AI | LangChain.js |
|---|---|---|---|---|
| Modelo de chat (0) | `ChatOllama`, `ChatAnthropic` | `ChatModel` (`OllamaChatModel`) | `ChatModel` + `ChatClient` | `ChatOllama` (`@langchain/ollama`) |
| Modelo de embedding (2) | `HuggingFaceEmbeddings`, `OllamaEmbeddings` | `EmbeddingModel` (`OnnxEmbeddingModel`, `OllamaEmbeddingModel`) | `EmbeddingModel` | `OllamaEmbeddings` |
| Documento e chunk (3, 4) | `Document` | `Document` → `TextSegment` | `Document` | `Document` |
| Divisor (4) | `RecursiveCharacterTextSplitter` | `DocumentSplitters.recursive(...)` | `TokenTextSplitter` | `RecursiveCharacterTextSplitter` (`@langchain/textsplitters`) |
| Banco vetorial (5) | `VectorStore` (`Chroma`, `PGVector`) | `EmbeddingStore` (`InMemoryEmbeddingStore`, `PgVectorEmbeddingStore`) | `VectorStore` (`PgVectorStore`) | `VectorStore` (`MemoryVectorStore`, `PGVectorStore`) |
| Filtro de metadados (5) | `filter={"doc": "lgpd"}` | `metadataKey("doc").isEqualTo("lgpd")` | `"doc == 'lgpd'"` (expressão portátil) | `filter` (depende do store) |
| Recuperação (1, 6) | `as_retriever()` | `ContentRetriever` | `DocumentRetriever` | `asRetriever()` |
| RAG montado (1, 7) | cadeia LCEL ou agente com ferramenta | `AiServices` + `RetrievalAugmentor` | `ChatClient` + `QuestionAnswerAdvisor` ou `RetrievalAugmentationAdvisor` | agente (`createAgent`) com ferramenta de busca |
| Transformar a consulta (6) | `MultiQueryRetriever` | `QueryTransformer` | `RewriteQueryTransformer`, `MultiQueryExpander` | um prompt de reescrita + várias buscas (módulo 6) |
| Agentes (10) | `create_agent`, LangGraph | `@Tool` em AI Services | `@Tool` no `ChatClient` | `createAgent`, LangGraph.js |
| Observabilidade (9, 12) | LangSmith, Langfuse, OpenTelemetry | *listeners* de modelo; integrações com Micrometer e OpenTelemetry | observações do **Micrometer** (métricas e spans) | LangSmith |

Os nomes mudam, a arquitetura é a mesma. Quem leu os módulos 1 a 7 reconhece cada caixa.

## 13.3 LangChain4j, pelo lab 11

O [LangChain4j](https://docs.langchain4j.dev/) é uma biblioteca Java sem dependência de framework (há integrações com Spring Boot e Quarkus). O lab 11 refaz o RAG do lab 02 em Java 21 + LangChain4j 1.25, com **os mesmos** corpus, chunking, modelo de embedding, prompt e golden set.

**Embeddings em processo.** O `OnnxEmbeddingModel` roda qualquer modelo exportado para ONNX dentro da JVM, sem servidor. O repositório do `multilingual-e5-small` no Hugging Face já traz o `.onnx` e o tokenizer, então o lab usa exatamente o modelo dos labs Python:

```java
EmbeddingModel e5 = new OnnxEmbeddingModel(
        Path.of("models/model.onnx"), Path.of("models/tokenizer.json"), PoolingMode.MEAN);
```

O E5 exige os prefixos `query:` e `passage:` (módulo 2), e o `EmbeddingModel` não sabe disso. O lab resolve com um *decorator* que acrescenta o prefixo e delega, com uma visão para indexar e outra para buscar. Se você esquecer o prefixo, nada quebra: a recuperação só fica pior, sem aviso.

**AI Services.** Você declara uma interface e o LangChain4j gera a implementação, como um repositório do Spring Data:

```java
public interface Assistente {
    @SystemMessage("Você é um assistente que responde ... Responda APENAS com base nos documentos ...")
    Result<String> responder(String pergunta);
}

Assistente assistente = AiServices.builder(Assistente.class)
        .chatModel(OllamaChatModel.builder().modelName("gemma3:4b").temperature(0.0).build())
        .retrievalAugmentor(DefaultRetrievalAugmentor.builder()
                .contentRetriever(EmbeddingStoreContentRetriever.builder()
                        .embeddingStore(store).embeddingModel(e5Queries).maxResults(5).build())
                .contentInjector((contents, msg) -> UserMessage.from(
                        formatarEmXml(contents) + "\n\nPergunta: " + ((UserMessage) msg).singleText()))
                .build())
        .build();

Result<String> r = assistente.responder("Em quanto tempo a empresa precisa me entregar a cópia dos dados?");
r.content();   // a resposta
r.sources();   // os trechos usados: é com eles que você mostra as fontes
```

O injetor padrão do LangChain4j junta os trechos com uma linha em branco. O lab troca por um *lambda* que os numera em XML, como no módulo 7, para o modelo citar `[1]`, `[2]`.

### Resultado: os mesmos números do Python

| | Lab 02 (Python) | Lab 11 (Java) |
|---|---|---|
| Chunks | 152 | 152 |
| Hit rate@1 / @5 | 54,5% / 93,9% | 54,5% / 93,9% |
| MRR@5 | 0,689 | 0,689 |
| Cosseno entre os vetores dos dois para a mesma pergunta | | 0,99999997 |

A diferença entre os vetores é de 10⁻⁷, o ruído de ponto flutuante entre PyTorch e ONNX Runtime. A recuperação é idêntica. Para o seu time, isso tem uma consequência prática: **dá para prototipar e avaliar em Python e servir em Java** sem perder qualidade, desde que modelo, chunking e prefixos sejam os mesmos. O que garante isso é a medição no mesmo golden set, e não a confiança na tradução.

### pgvector e a busca híbrida que não disparava

O `PgVectorEmbeddingStore` tem um modo híbrido (vetor + *full-text* do Postgres, fundidos por RRF). No golden set, o híbrido deu **exatamente** o mesmo resultado que o vetorial. Lendo o SQL gerado, a parte textual usa `plainto_tsquery`, que exige **todas** as palavras da consulta no trecho. Nenhuma das 33 perguntas de cidadão casa assim, então o híbrido virava busca vetorial pura, sem aviso.

| Conjunto | Perguntas com algum resultado no full-text (`AND`) | MRR@5 vetorial | MRR@5 híbrido |
|---|---|---|---|
| golden (33, linguagem de cidadão) | 0 | 0,689 | 0,689 |
| lexical (12, "art. 52 da LGPD", siglas) | 9 | 0,833 | **0,875** |

Nas consultas curtas e exatas, o híbrido ajuda, como no módulo 6. Nas perguntas longas, ele não atrapalha porque nunca dispara. É um bom exemplo de **ler o que a biblioteca faz** antes de confiar no nome do modo: uma busca lexical com semântica de `OR` (como o BM25 do lab 06) teria um comportamento bem diferente.

## 13.4 Spring AI: o jeito Spring

O [Spring AI](https://docs.spring.io/spring-ai/reference/) segue as convenções do Spring Boot: **starters** e autoconfiguração, beans injetáveis e propriedades no `application.properties`. Para o RAG deste material:

```xml
<dependency>
    <groupId>org.springframework.ai</groupId>
    <artifactId>spring-ai-starter-model-ollama</artifactId>
</dependency>
<dependency>
    <groupId>org.springframework.ai</groupId>
    <artifactId>spring-ai-starter-vector-store-pgvector</artifactId>
</dependency>
<dependency>
    <groupId>org.springframework.ai</groupId>
    <artifactId>spring-ai-vector-store-advisor</artifactId>  <!-- QuestionAnswerAdvisor -->
</dependency>
```

```properties
spring.ai.ollama.base-url=http://localhost:11434
spring.ai.ollama.chat.model=gemma3:4b
spring.ai.ollama.embedding.model=embeddinggemma
spring.ai.vectorstore.pgvector.initialize-schema=true
spring.ai.vectorstore.pgvector.dimensions=768
```

O RAG em si é um **advisor**, um interceptador em volta da chamada ao modelo, como um filtro de servlet:

```java
@Service
class AssistenteLegislacao {
    private final ChatClient chat;

    AssistenteLegislacao(ChatClient.Builder builder, VectorStore store) {
        this.chat = builder
                .defaultSystem("Responda apenas com base no contexto. Se não houver resposta, diga que não sabe.")
                .defaultAdvisors(QuestionAnswerAdvisor.builder(store)
                        .searchRequest(SearchRequest.builder().topK(5).build())
                        .build())
                .build();
    }

    String responder(String pergunta, String lei) {
        return chat.prompt()
                .user(pergunta)
                // filtro de metadados por requisição, com a expressão portátil do Spring AI
                .advisors(a -> a.param(QuestionAnswerAdvisor.FILTER_EXPRESSION, "doc == '" + lei + "'"))
                .call()
                .content();
    }
}
```

!!! warning "Exemplo não executado neste material"
    O trecho acima segue a [documentação do Spring AI 2.1](https://docs.spring.io/spring-ai/reference/api/retrieval-augmented-generation.html) (dezembro de 2026), mas não faz parte dos labs. Monte o filtro a partir de valores validados (uma lista de leis permitidas), e não do texto do usuário: a expressão é interpretada, e concatenar entrada do usuário nela é o mesmo erro de uma consulta SQL montada com strings.

Para fluxos mais elaborados, o `RetrievalAugmentationAdvisor` (artefato `spring-ai-rag`) monta o RAG modular do módulo 6 com peças nomeadas: `RewriteQueryTransformer` e `MultiQueryExpander` antes da busca, `VectorStoreDocumentRetriever` na busca, `DocumentPostProcessor` para reranking e `ContextualQueryAugmenter` para decidir o que fazer quando nada é recuperado. Por padrão, ele **não deixa o modelo responder com contexto vazio**: é a recusa do módulo 7, já embutida.

A observabilidade vem do ecossistema Spring: cada chamada ao modelo, ao embedding e ao banco vetorial vira uma **observação do Micrometer**, ou seja, métrica e span, com contagem de tokens. Num serviço Spring que já exporta para Prometheus e Grafana ou para um backend OpenTelemetry, o RAG entra nos mesmos painéis (módulo 12).

## 13.5 LangChain.js

O LangChain.js acompanha a versão Python, com os mesmos nomes em *camelCase*. Na versão 1.x, o pacote `langchain` traz `createAgent` e `tool`; as integrações ficam em pacotes `@langchain/*`; e abstrações antigas, como o `MemoryVectorStore`, foram para `@langchain/classic`. O tutorial oficial de RAG monta o pipeline como um **agente com uma ferramenta de busca** (o padrão do módulo 10), usando a biblioteca Deep Agents. Abaixo, a versão mínima do mesmo padrão, com o `createAgent`:

```typescript
import { createAgent, tool } from "langchain";
import { ChatOllama, OllamaEmbeddings } from "@langchain/ollama";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import * as z from "zod";

const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 1200, chunkOverlap: 150 });
const chunks = await splitter.splitDocuments(docs);           // docs: Document[] com metadata.fonte
const store = await MemoryVectorStore.fromDocuments(chunks, new OllamaEmbeddings({ model: "embeddinggemma" }));

const buscarLeis = tool(
  async ({ consulta }) => {
    const trechos = await store.similaritySearch(consulta, 4);
    return trechos.map((d, i) => `[${i + 1}] ${d.metadata.fonte}\n${d.pageContent}`).join("\n\n");
  },
  {
    name: "buscar_leis",
    description: "Busca trechos da LGPD, do Marco Civil e da LAI.",
    schema: z.object({ consulta: z.string() }),
  },
);

const agente = createAgent({
  model: new ChatOllama({ model: "qwen3:4b-instruct", temperature: 0 }),
  tools: [buscarLeis],
  systemPrompt: "Responda só com base nos trechos retornados pela ferramenta e cite-os como [n].",
});
const r = await agente.invoke({ messages: [{ role: "user", content: "Qual o prazo de resposta da LAI?" }] });
```

!!! warning "Exemplo não executado neste material"
    Os imports e as assinaturas seguem a documentação oficial do LangChain.js 1.x (dezembro de 2026), mas o trecho não faz parte dos labs. Lembre-se do lab 09: com um modelo pequeno, o agente pode simplesmente **não chamar a ferramenta**. Se o seu caso é sempre buscar, chame `store.similaritySearch` direto e monte o prompt, sem agente.

O LangChain.js é a escolha natural quando o RAG mora num backend Node ou em funções *serverless* em TypeScript. Para embeddings sem servidor, o [Transformers.js](https://huggingface.co/docs/transformers.js) roda modelos ONNX como o E5 em Node e no navegador, o equivalente ao `OnnxEmbeddingModel` do Java.

## 13.6 LangChain4j ou Spring AI?

| Critério | LangChain4j | Spring AI |
|---|---|---|
| Dependência de framework | nenhuma (com integrações para Spring Boot e Quarkus) | Spring Boot |
| Estilo | biblioteca: você monta os objetos com *builders* | framework: starters, autoconfiguração, beans, propriedades |
| RAG | `AiServices` + `RetrievalAugmentor` (Easy, Naive e Advanced RAG) | `ChatClient` + advisors (`QuestionAnswerAdvisor`, `RetrievalAugmentationAdvisor`) |
| Embeddings em processo | sim (`langchain4j-embeddings`, ONNX) | via modelos ONNX (`TransformersEmbeddingModel`) ou serviços |
| Observabilidade | *listeners*; integrações | Micrometer nativo (métricas, spans, tokens) |
| Quando escolher | serviço fora do Spring, Quarkus, CLI, ou quando quer controle peça a peça | a aplicação já é Spring Boot e você quer o RAG nos padrões do resto do código |

Os dois são maduros e cobrem o que este material ensina. A decisão costuma vir do resto da sua *stack*, não do RAG.

## 13.7 Armadilhas comuns

- **Prefixos e normalização somem na tradução.** O E5 precisa de `query:`/`passage:`; outros modelos pedem outras instruções. Uma biblioteca nova com o "mesmo modelo" pode estar usando outro *pooling* ou outro truncamento. Compare os vetores com os do Python (o lab 11 tem o comando `embed` para isso) antes de confiar.
- **Artefatos beta.** No LangChain4j 1.25, o núcleo é estável (`1.25.0`), mas módulos como `langchain4j-embeddings` e `langchain4j-pgvector` saem como `1.25.0-beta35`. Fixe as versões e leia as notas de versão ao atualizar.
- **O nome do modo não diz o que ele faz.** O "híbrido" do pgvector exige todas as palavras (seção 13.3). Teste cada técnica no seu golden set, em qualquer linguagem.
- **Timeouts.** Em CPU, um LLM local leva dezenas de segundos. Clientes HTTP com *timeout* padrão curto falham de forma intermitente; configure o *timeout* do modelo de chat explicitamente (o lab usa 5 minutos).
- **Chamadas bloqueantes.** Chamadas a LLM são I/O longo. Na JVM 21, *virtual threads* resolvem isso sem precisar de código reativo; em Node, tudo já é assíncrono, mas cuidado com processamento pesado (como embeddings em processo) travando o *event loop*.

!!! lab "Na prática"
    O [lab 11](../labs.md#lab-11-rag-em-java-bonus) traz o RAG em Java com LangChain4j: o chunking traduzido, os embeddings ONNX, o AI Service, o pgvector vetorial e híbrido, e a avaliação no golden set.

## Autoavaliação

??? question "1. O que precisa ser igual para um RAG em Java recuperar exatamente como o protótipo em Python?"
    O modelo de embedding (mesmos pesos, *pooling* e normalização), os prefixos de consulta e documento, as regras de chunking e os metadados usados na avaliação. O lab 11 mostra que, com isso igual, os vetores coincidem até 10⁻⁷ e as métricas são idênticas.

??? question "2. Qual é o equivalente, no Spring AI, ao `RetrievalAugmentor` do LangChain4j?"
    Os advisors do `ChatClient`: o `QuestionAnswerAdvisor` para o fluxo simples e o `RetrievalAugmentationAdvisor` para o fluxo modular, com transformadores de consulta, recuperador, pós-processadores e aumentador.

??? question "3. Por que a busca híbrida do `PgVectorEmbeddingStore` deu o mesmo resultado que a vetorial no golden set?"
    Porque a parte textual usa `plainto_tsquery`, que exige todas as palavras da consulta no documento. Perguntas longas em linguagem natural nunca casam, e o resultado fica só com a parte vetorial.

??? question "4. Num serviço Spring Boot, como o RAG entra na observabilidade que já existe?"
    O Spring AI registra observações do Micrometer para chamadas de chat, embedding e banco vetorial. Elas viram métricas e spans no mesmo backend do resto da aplicação, com contagem de tokens.

??? question "5. Por que separar \"serviço em Java\" e \"avaliação em Python\" pode ser uma boa divisão?"
    O serviço fica na stack e nas práticas da empresa; a avaliação usa o ecossistema Python (RAGAS, juízes, notebooks). As duas partes leem o mesmo golden set, e o portão de regressão compara os números.

## Referências

- LangChain4j. [Documentação](https://docs.langchain4j.dev/): [RAG](https://docs.langchain4j.dev/tutorials/rag) e [AI Services](https://docs.langchain4j.dev/tutorials/ai-services).
- Spring AI. [Referência](https://docs.spring.io/spring-ai/reference/): [Retrieval Augmented Generation](https://docs.spring.io/spring-ai/reference/api/retrieval-augmented-generation.html), [PGvector](https://docs.spring.io/spring-ai/reference/api/vectordbs/pgvector.html), [Ollama Chat](https://docs.spring.io/spring-ai/reference/api/chat/ollama-chat.html), [ETL Pipeline](https://docs.spring.io/spring-ai/reference/api/etl-pipeline.html) e [Observability](https://docs.spring.io/spring-ai/reference/observability/index.html).
- LangChain.js. [Tutorial de RAG](https://docs.langchain.com/oss/javascript/langchain/rag), [base de conhecimento](https://docs.langchain.com/oss/javascript/langchain/knowledge-base) e [agentes](https://docs.langchain.com/oss/javascript/langchain/agents).
- Hugging Face. [Transformers.js](https://huggingface.co/docs/transformers.js) e o modelo [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (com a pasta `onnx/`).
- ONNX Runtime. [Repositório e documentação](https://github.com/microsoft/onnxruntime).
- PostgreSQL. [Controlling Text Search (`plainto_tsquery`, `websearch_to_tsquery`)](https://www.postgresql.org/docs/current/textsearch-controls.html).
