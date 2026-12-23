# Trilha de leitura

Uma seleção do que vale ler, na ordem em que ajuda, com o motivo de cada escolha. Todas as referências aparecem também nos módulos, junto do assunto que tratam. Se você só tiver tempo para cinco leituras, fique com as marcadas com ⭐.

## 1. A ideia e o mapa

- ⭐ Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). O artigo que deu nome ao RAG. Leia a introdução e a seção de método: a arquitetura é mais simples do que o nome sugere.
- Gao et al. (2023). [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997). O mapa do campo: RAG ingênuo, avançado e modular. Bom para situar cada técnica que você encontrar depois.
- ⭐ Barnett et al. (2024). [Seven Failure Points When Engineering a Retrieval Augmented Generation System](https://arxiv.org/abs/2401.05856). Curto e prático: onde RAG quebra em projetos reais. É a lista de verificação que os módulos 3 a 9 detalham.
- Chip Huyen (2025). *AI Engineering* (O'Reilly). O livro de referência sobre engenharia com modelos de fundação, com capítulos sobre RAG, avaliação e produção.

## 2. Embeddings e busca

- Reimers & Gurevych (2019). [Sentence-BERT](https://arxiv.org/abs/1908.10084). Como se treina um modelo para que a similaridade de cosseno signifique "mesmo assunto". Explica por que bi-encoders são rápidos e cross-encoders são precisos.
- Karpukhin et al. (2020). [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906). A virada da busca lexical para a densa em perguntas e respostas.
- Muennighoff et al. (2022). [MTEB](https://arxiv.org/abs/2210.07316) e o [leaderboard](https://huggingface.co/spaces/mteb/leaderboard). Para escolher modelo de embedding com dados, lembrando que o seu golden set vale mais que qualquer ranking.
- Malkov & Yashunin (2016). [HNSW](https://arxiv.org/abs/1603.09320). O índice que quase todo banco vetorial usa. Com a [introdução visual da Pinecone](https://www.pinecone.io/learn/series/faiss/hnsw/), fica fácil.
- Cormack, Clarke & Büttcher (2009). [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf). Quatro páginas que explicam a fusão usada em toda busca híbrida.
- Nogueira & Cho (2019). [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085). A origem do reranking com cross-encoder, a técnica que mais rendeu no lab 06.

## 3. Chunking e contexto

- ⭐ Anthropic (2024). [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval). Mostra, com números, como um pouco de contexto em cada chunk melhora a busca. Inspirou o experimento de cabeçalho do lab 04.
- Smith & Troynikov (2024). [Evaluating Chunking Strategies for Retrieval](https://research.trychroma.com/evaluating-chunking). Avaliação cuidadosa de estratégias de chunking, com a conclusão de que não há vencedor universal.
- Liu et al. (2023). [Lost in the Middle](https://arxiv.org/abs/2307.03172). Por que a posição dos documentos no prompt importa, e por que mais contexto não é sempre melhor.

## 4. Avaliação

- ⭐ Hamel Husain. [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/). O argumento mais convincente para começar a avaliar cedo, escrito por quem faz isso em produção.
- Hamel Husain. [Creating a LLM-as-a-Judge That Drives Business Results](https://hamel.dev/blog/posts/llm-judge/). Como fazer um juiz LLM que se possa confiar, incluindo a meta-avaliação do lab 07.
- Es et al. (2023). [RAGAS](https://arxiv.org/abs/2309.15217). As métricas de fidelidade e relevância que viraram padrão.
- Zheng et al. (2023). [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685). Os vieses dos juízes LLM (posição, verbosidade, autopreferência).

## 5. Agentes e além do texto

- ⭐ Anthropic (2024). [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents). *Workflows* × agentes, e o conselho que o lab 09 confirmou: comece pelo mais simples.
- Yan et al. (2024). [Corrective RAG](https://arxiv.org/abs/2401.15884) e Asai et al. (2023). [Self-RAG](https://arxiv.org/abs/2310.11511). Os padrões de decisão do módulo 10.
- Edge et al. (2024). [From Local to Global: A Graph RAG Approach](https://arxiv.org/abs/2404.16130). O GraphRAG da Microsoft, para perguntas de síntese sobre um corpus inteiro.
- Faysse et al. (2024). [ColPali](https://arxiv.org/abs/2407.01449). RAG sobre a imagem da página, sem OCR.

## 6. Produção e segurança

- OWASP. [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/). A lista de riscos que todo time deveria revisar antes de lançar.
- Greshake et al. (2023). [Not what you've signed up for](https://arxiv.org/abs/2302.12173). O artigo que mostrou a injeção indireta em aplicações reais. Essencial para quem indexa conteúdo de terceiros.
- Hines et al. (2024). [Spotlighting](https://arxiv.org/abs/2403.14720). Defesas por marcação dos dados no prompt, com medições.
- Morris et al. (2023). [Text Embeddings Reveal (Almost) As Much As Text](https://arxiv.org/abs/2310.06816). Por que vetores precisam da mesma proteção que o texto.

## 7. Documentação de referência

| Para | Onde |
|---|---|
| LangChain e LangGraph (Python) | [docs.langchain.com](https://docs.langchain.com/oss/python/langchain/rag) |
| LangChain4j | [docs.langchain4j.dev](https://docs.langchain4j.dev/tutorials/rag) |
| Spring AI | [docs.spring.io/spring-ai](https://docs.spring.io/spring-ai/reference/api/retrieval-augmented-generation.html) |
| Sentence-Transformers (embeddings e rerankers) | [sbert.net](https://www.sbert.net/) |
| pgvector | [github.com/pgvector/pgvector](https://github.com/pgvector/pgvector) |
| Ollama | [docs.ollama.com](https://docs.ollama.com/capabilities/structured-outputs) |
| API Claude | [platform.claude.com/docs](https://platform.claude.com/docs) |
| Model Context Protocol | [modelcontextprotocol.io](https://modelcontextprotocol.io/) |
