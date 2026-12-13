# Glossário

Termos em inglês são mantidos quando é assim que aparecem na documentação e no mercado.

| Termo | Definição | Módulo |
|---|---|---|
| **ANN** (*Approximate Nearest Neighbor*) | busca de vizinhos mais próximos que troca exatidão por velocidade (HNSW, IVF…) | 5 |
| **Alucinação** | conteúdo fluente e confiante que não é sustentado pelos fatos ou pelo contexto | 0 |
| **BM25** | função de ranqueamento léxica clássica (por termos), base de buscadores como Elasticsearch | 2, 6 |
| **Bi-encoder** | modelo que codifica pergunta e documento separadamente em vetores; usado na recuperação | 2 |
| **Chunk** | pedaço de documento que é embeddado, recuperado e enviado ao LLM | 1, 4 |
| **Chunking** | estratégia de divisão de documentos em chunks | 4 |
| **Cross-encoder** | modelo que lê pergunta e documento juntos e dá um score; usado no reranking | 2, 6 |
| **Embedding** | vetor denso que representa o significado de um texto | 2 |
| **Faithfulness** (fidelidade) | grau em que a resposta é sustentada pelo contexto recuperado | 0, 9 |
| **Fine-tuning** | ajuste dos pesos de um modelo com dados adicionais | 0 |
| **Golden set** | conjunto de perguntas com respostas e/ou fontes de referência para avaliação | 9 |
| **Grounding** | ancorar a resposta do modelo em fontes fornecidas | 1, 7 |
| **Hit rate@k** | fração das perguntas em que algum documento relevante aparece no top-*k* | 9 |
| **HNSW** | índice ANN baseado em grafos navegáveis em camadas; o mais usado em bancos vetoriais | 5 |
| **HyDE** | gerar uma resposta hipotética e buscar com o embedding dela, em vez do da pergunta | 6 |
| **Janela de contexto** | máximo de tokens que o modelo processa em uma chamada | 0 |
| **LCEL** | LangChain Expression Language: composição de componentes com o operador `\|` | 3, 8 |
| **Lost in the middle** | modelos usam pior a informação no meio de contextos longos | 0, 7 |
| **Matryoshka** | embeddings treinados para que prefixos do vetor também sejam embeddings úteis | 2 |
| **MRR** (*Mean Reciprocal Rank*) | média de 1/posição do primeiro resultado relevante | 9 |
| **MTEB** | benchmark público de modelos de embedding | 2 |
| **Prompt injection** | instruções maliciosas embutidas na entrada ou nos documentos recuperados | 12 |
| **RAG** | *Retrieval-Augmented Generation*: recuperar trechos relevantes e colocá-los no prompt do LLM | 1 |
| **Recall@k** | fração dos documentos relevantes que aparecem no top-*k* | 9 |
| **Reranking** | reordenar os candidatos recuperados com um modelo mais preciso | 6 |
| **RRF** (*Reciprocal Rank Fusion*) | combinar rankings de buscas diferentes somando 1/(c + posição) | 6 |
| **Similaridade de cosseno** | cosseno do ângulo entre dois vetores; com vetores normalizados, igual ao produto escalar | 2 |
| **Token** | unidade de texto do modelo (pedaço de palavra); tudo é medido e cobrado em tokens | 0 |
| **Top-k** | os *k* resultados mais similares de uma busca | 1 |
| **Vector store** | banco que armazena vetores e faz busca por similaridade | 1, 5 |
