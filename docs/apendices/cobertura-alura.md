# Cobertura dos cursos da Alura

Os cursos da Alura que serviram de ponto de partida foram consultados em 13/12/2026. Esta página mapeia cada tópico das ementas para o módulo correspondente deste material. Assim você pode usar os cursos como complemento em vídeo, ou conferir se nada ficou de fora.

## Os cursos

| Curso | Carga | Foco | Stack citada |
|---|---|---|---|
| [Arquiteturas RAG com LLMs: embeddings, busca semântica e criação de agentes com LangChain](https://www.alura.com.br/curso-online-langchain-chatbots-rag) | 8h | fundamentos: LLM, embeddings, chunking, vector stores, pipeline completo | LangChain, FAISS, ChromaDB, re-rank |
| [Flash Skills: RAG e Agentes de IA](https://www.alura.com.br/curso-online-flash-skills-rag-agentes-ia) | 2h | visão rápida: RAG com PDF e agente com memória | Google Colab, PyPDF, LangChain, LangGraph |
| [LangChain: criando chatbots inteligentes com RAG](https://www.alura.com.br/curso-online-langchain-criando-chatbots-inteligentes-rag) | 16h | alucinação, ETL/chunking, cadeias de conversação, avaliação, busca híbrida | LangChain, Google Gemini |
| [LangChain: Técnicas Avançadas de RAG](https://www.alura.com.br/curso-online-langchain-rag-avancado) | 10h | reestruturação de consultas, recuperação avançada, monitoramento e avaliação | LangChain, Ollama, LangSmith, QA-Eval |

A página [conteudo/langchain-chatbots-rag](https://www.alura.com.br/conteudo/langchain-chatbots-rag) mostra as primeiras aulas do primeiro curso. Os projetos práticos de lá são chatbots sobre regras de futebol, bulas de remédio e políticas de RH.

## Mapa tópico → módulo

| Tópico das ementas | Curso(s) | Módulo / lab |
|---|---|---|
| Fundamentos de LLMs, Transformer, alucinações | Arquiteturas RAG; Chatbots inteligentes | [0](../00-fundamentos/index.md) |
| Fine-tuning × RAG | Arquiteturas RAG | [0.6](../00-fundamentos/index.md#06-como-dar-conhecimento-novo-a-um-llm-as-quatro-opcoes) |
| Conectar-se a um LLM; criação e otimização de prompts | Flash Skills | [0.7](../00-fundamentos/index.md#07-chamando-um-llm-em-codigo), [1.3](../01-anatomia-rag/index.md#13-o-prompt-de-rag), 7 |
| Arquitetura RAG | todos | [1](../01-anatomia-rag/index.md), lab 02 |
| Embeddings e similaridade de cosseno | Arquiteturas RAG; Chatbots inteligentes | [2](../02-embeddings/index.md), lab 01 |
| Leitura de PDF (PyPDF), documentos estruturados e não estruturados | Flash Skills; Arquiteturas RAG | 3 *(Fase 2)* |
| ETL/ELT, pré-processamento | Chatbots inteligentes | 3 *(Fase 2)* |
| Chunking, overlapping, metadados | Arquiteturas RAG; Avançado | 4 *(Fase 2)*, lab 02 (versão simples) |
| Vector stores (FAISS, ChromaDB), indexação | Arquiteturas RAG; Avançado | 5 *(Fase 2)*, lab 02 (numpy) |
| Re-rank | Arquiteturas RAG | 6 *(Fase 3)* |
| Reestruturação de consultas, recuperação avançada | Avançado | 6 *(Fase 3)* |
| Busca híbrida | Chatbots inteligentes | 6 *(Fase 3)* |
| Cadeias de conversação, chatbot com memória | Chatbots inteligentes; Flash Skills | 8 *(Fase 3)* |
| Avaliação de resultados, QA-Eval | Chatbots inteligentes; Avançado | 9 *(Fase 3)*, lab 02 `eval` (versão simples) |
| Debug e monitoramento com LangSmith | Avançado | 9, 12 |
| Agentes (LangChain/LangGraph) | Arquiteturas RAG; Flash Skills | 10 *(Fase 4)* |
| Modelos locais (Ollama) | Avançado | 12, 13 *(como alternativa de deploy)* |
| Ambiente (virtualenv, Jupyter, Colab) | Avançado; Flash Skills | [Como estudar](../como-estudar.md), [Python para devs Java](python-para-devs-java.md) |

## O que este material cobre além das ementas

- RAG **sem framework**, para entender o que o LangChain abstrai (lab 02).
- Matemática mínima de similaridade, alta dimensão, prefixos de modelos, truncamento e calibração de scores (módulo 2).
- Índices ANN por dentro (HNSW, IVF, PQ) e quantização (módulo 5).
- Contextual Retrieval, late chunking, ColBERT/ColPali, GraphRAG (módulos 4, 6 e 11).
- RAG agêntico com padrões publicados: CRAG, Self-RAG, Adaptive RAG (módulo 10).
- Produção: segurança (prompt injection, ACL), custo, cache, observabilidade (módulo 12).
- Ponte para Java: Spring AI / LangChain4j (módulo 13 e lab 11).
