# Lab 11 (bônus): RAG em Java com LangChain4j

O RAG do lab 02 em Java 21 + LangChain4j 1.25: mesmo corpus, mesmo chunking, mesmo modelo de embedding (`intfloat/multilingual-e5-small`, rodando em processo via ONNX Runtime) e o mesmo golden set. A recuperação dá **exatamente** os números do Python. Teoria no módulo 13.

Pré-requisitos: JDK 21+ e Maven 3.9+. O Ollama só é necessário para o `ask`, e o Docker só para o pgvector.

```bash
cd labs/11-rag-java
mvn -q exec:java -Dexec.args="eval"            # 1ª vez baixa o modelo ONNX (~470 MB) para models/
mvn -q exec:java -Dexec.args="search 'prazo para entregar a cópia dos dados'"
mvn -q exec:java -Dexec.args="ask 'Em quanto tempo a empresa precisa me entregar a cópia completa dos meus dados?'"
mvn -q test                                    # JUnit: chunking, citação, avaliação (sem rede)

# pgvector (o Postgres do lab 05)
(cd ../05-vector-dbs && docker compose up -d postgres)
mvn -q exec:java -Dexec.args="eval --store pgvector --rebuild"
mvn -q exec:java -Dexec.args="eval --store pgvector --hybrid --golden qa_lexical"
```

| Arquivo | O que tem |
|---|---|
| `Corpus.java` | carga do corpus e chunking, traduzidos linha a linha do lab 02 |
| `E5Embeddings.java` | `OnnxEmbeddingModel` com os prefixos `query:`/`passage:` do E5 (decorator) |
| `Stores.java` | `InMemoryEmbeddingStore` (salvo em JSON) ou `PgVectorEmbeddingStore` (vetorial ou híbrido) |
| `Assistente.java` | o AI Service: interface + `@SystemMessage`, implementada pelo LangChain4j |
| `Main.java` | CLI: `index`, `search`, `ask`, `eval`, `embed`; injetor de contexto em XML numerado |

Variáveis opcionais: `RAG_OLLAMA_MODEL` (padrão `gemma3:4b`), `OLLAMA_HOST_URL`, `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`, `PGDATABASE`.
