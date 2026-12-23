# Estudos de RAG

**Retrieval-Augmented Generation, da teoria à produção**: um material de referência para quem já é engenheiro de software e quer entender RAG a fundo. A ideia é que você **não precise garimpar** tutoriais espalhados pela internet.

```mermaid
flowchart LR
    F["Fundamentos<br/>módulos 0–2"] --> N["Núcleo<br/>módulos 3–5"]
    N --> A["Avançado<br/>módulos 6–9"]
    A --> AG["Agentes e além<br/>módulos 10–11"]
    AG --> P["Produção e ecossistema<br/>módulos 12–13"]
```

## Como o material está organizado

- **Módulos (teoria)**: cada um traz objetivos, conceitos com diagramas, trade-offs de engenharia, armadilhas comuns, autoavaliação e referências selecionadas.
- **[Laboratórios](labs.md) (prática)**: subprojetos executáveis em `labs/`. Todos usam o **mesmo corpus**, a legislação brasileira de dados e internet (LGPD, Marco Civil, LAI), e o **mesmo conjunto de perguntas de referência**, para que cada técnica nova apareça como ganho **medido**.
- **[Projeto final](projeto-final.md)**: um RAG com as práticas de produção (ingestão incremental, controle de acesso, defesas contra prompt injection, cache, traces, portão no CI), com cada prática medida.
- **Apêndices**: Python para quem vem de Java/JS, glossário, consulta rápida, trilha de leitura e a cobertura dos cursos da Alura.

## Status

| Módulo | Tema | Status |
|---|---|---|
| 0 | [Fundamentos de LLM](00-fundamentos/index.md) | ✅ |
| 1 | [Anatomia do RAG](01-anatomia-rag/index.md) | ✅ |
| 2 | [Embeddings](02-embeddings/index.md) | ✅ |
| 3 | [Ingestão e parsing](03-ingestao/index.md) | ✅ |
| 4 | [Chunking](04-chunking/index.md) | ✅ |
| 5 | [Bancos vetoriais](05-bancos-vetoriais/index.md) | ✅ |
| 6 | [Recuperação avançada](06-recuperacao-avancada/index.md) | ✅ |
| 7 | [Geração](07-geracao/index.md) | ✅ |
| 8 | [RAG conversacional](08-conversacional/index.md) | ✅ |
| 9 | [Avaliação](09-avaliacao/index.md) | ✅ |
| 10 | [RAG agêntico](10-rag-agentico/index.md) | ✅ |
| 11 | [Além do texto (GraphRAG, multimodal, Text-to-SQL)](11-alem-do-texto/index.md) | ✅ |
| 12 | [Produção](12-producao/index.md) | ✅ |
| 13 | [Ecossistema JVM e JS](13-ecossistema/index.md) | ✅ |
| — | [Projeto final](projeto-final.md) | ✅ |

## Stack

| Peça | Escolha | Por quê |
|---|---|---|
| Linguagem dos labs | Python 3.12+ com [`uv`](https://docs.astral.sh/uv/) | ecossistema de IA; `uv` é o "Maven/npm" moderno do Python |
| LLM | **Ollama** com modelos abertos locais (padrão `gemma3:4b`); Claude via API opcional | roda sem custo e sem chave; o Claude entra para comparar com um modelo de ponta |
| Embeddings | open-source locais via `sentence-transformers` (padrão `intfloat/multilingual-e5-small`) | sem custo por chamada, multilíngue, roda em CPU |
| Frameworks | LangChain / LangGraph (a partir do lab 03) | os mais usados no mercado e nos cursos |
| Bancos vetoriais | numpy → Chroma, pgvector, Qdrant | do mais simples ao de produção |
| Trilha Java (bônus) | LangChain4j + ONNX + pgvector (lab 11); Spring AI no módulo 13 | ponte para o seu ecossistema |
