# Glossário

Termos em inglês são mantidos quando é assim que aparecem na documentação e no mercado.

| Termo | Definição | Módulo |
|---|---|---|
| **Alucinação** | conteúdo fluente e confiante que não é sustentado pelos fatos ou pelo contexto | 0 |
| **ANN** (*Approximate Nearest Neighbor*) | busca de vizinhos mais próximos que troca exatidão por velocidade (HNSW, IVF…) | 5 |
| **Bi-encoder** | modelo que codifica pergunta e documento separadamente em vetores; usado na recuperação | 2 |
| **BM25** | função de ranqueamento léxica clássica (por termos), base de buscadores como Elasticsearch | 2, 6 |
| **Cabeçalho de contexto** | prefixo com o caminho do chunk no documento (lei › capítulo › artigo), adicionado antes do embedding | 4 |
| **Checkpointer** | componente do LangGraph que salva o estado do grafo a cada passo, por `thread_id`; dá memória às conversas | 8 |
| **Chunk** | pedaço de documento que é embeddado, recuperado e enviado ao LLM | 1, 4 |
| **Chunking** | estratégia de divisão de documentos em chunks | 4 |
| **Condensação da pergunta** (*condense question*) | reescrever a pergunta de acompanhamento como pergunta autônoma, usando o histórico, antes da busca | 8 |
| **Contextual Retrieval** | técnica da Anthropic: um LLM escreve um contexto curto para cada chunk, prefixado antes do embedding e do BM25 | 4 |
| **Cross-encoder** | modelo que lê pergunta e documento juntos e dá um score; usado no reranking | 2, 6 |
| **efSearch** | parâmetro de busca do HNSW: tamanho da lista de candidatos; maior = mais recall e mais latência | 5 |
| **Embedding** | vetor denso que representa o significado de um texto | 2 |
| **Faithfulness** (fidelidade) | grau em que a resposta é sustentada pelo contexto recuperado | 0, 9 |
| **Fine-tuning** | ajuste dos pesos de um modelo com dados adicionais | 0 |
| **Golden set** | conjunto de perguntas com respostas e/ou fontes de referência para avaliação | 9 |
| **Grounding** | ancorar a resposta do modelo em fontes fornecidas | 1, 7 |
| **Hit rate@k** | fração das perguntas em que algum documento relevante aparece no top-*k* | 9 |
| **HNSW** | índice ANN baseado em grafos navegáveis em camadas; o mais usado em bancos vetoriais | 5 |
| **HyDE** | gerar uma resposta hipotética e buscar com o embedding dela, em vez do da pergunta | 6 |
| **IVF** (*Inverted File*) | índice ANN que agrupa os vetores com k-means e visita só os `nprobe` grupos mais próximos | 5 |
| **Janela de contexto** | máximo de tokens que o modelo processa em uma chamada | 0 |
| **Late chunking** | embeddar o documento inteiro e só depois recortar os vetores por chunk | 4 |
| **LCEL** | LangChain Expression Language: composição de componentes com o operador `\|` | 3, 8 |
| **LLM-as-judge** | usar um LLM, com rubrica e referência, para dar nota às respostas de outro LLM | 9 |
| **Loader** | componente que lê um arquivo ou fonte e devolve `Document`s (texto + metadados) | 3 |
| **Lost in the middle** | modelos usam pior a informação no meio de contextos longos | 0, 7 |
| **Matryoshka** | embeddings treinados para que prefixos do vetor também sejam embeddings úteis | 2 |
| **Meta-avaliação** | medir a qualidade do próprio avaliador (ex.: o juiz) com casos de resposta conhecida | 9 |
| **MMR** (*Maximal Marginal Relevance*) | seleção que equilibra relevância e diversidade entre os trechos recuperados | 6 |
| **MRR** (*Mean Reciprocal Rank*) | média de 1/posição do primeiro resultado relevante | 9 |
| **MTEB** | benchmark público de modelos de embedding | 2 |
| **Multi-query** | um LLM reescreve a pergunta de várias formas; os resultados de cada busca são fundidos | 6 |
| **nDCG** | métrica de ranqueamento que dá peso decrescente às posições e normaliza pelo ranking ideal | 9 |
| **Overlap** (sobreposição) | trecho repetido entre chunks vizinhos para não perder frases na fronteira | 4 |
| **Parent-child** (*small-to-big*) | buscar em pedaços pequenos (filhos) e entregar ao LLM o trecho maior (pai) | 4 |
| **Portão de regressão** | etapa de CI que roda a avaliação e falha se uma métrica cair abaixo do limite | 9 |
| **Pós-filtro** | aplicar o filtro de metadados depois da busca ANN; pode devolver menos que *k* resultados | 5 |
| **PQ** (*Product Quantization*) | compressão de vetores em subvetores codificados por dicionários; reduz memória à custa de recall | 5 |
| **Precisão@k** | fração dos *k* trechos recuperados que são relevantes | 9 |
| **Prompt injection** | instruções maliciosas embutidas na entrada ou nos documentos recuperados | 12 |
| **Quantização** | representar vetores com menos bits (float16, int8, PQ, binária) | 2, 5 |
| **RAG** | *Retrieval-Augmented Generation*: recuperar trechos relevantes e colocá-los no prompt do LLM | 1 |
| **Recall@k** | fração dos documentos relevantes que aparecem no top-*k* | 9 |
| **Recall@k (ANN)** | fração dos *k* vizinhos exatos que o índice aproximado encontrou | 5 |
| **Reranking** | reordenar os candidatos recuperados com um modelo mais preciso | 6 |
| **RRF** (*Reciprocal Rank Fusion*) | combinar rankings de buscas diferentes somando 1/(c + posição) | 6 |
| **Similaridade de cosseno** | cosseno do ângulo entre dois vetores; com vetores normalizados, igual ao produto escalar | 2 |
| **Splitter** | componente que parte documentos em chunks (ex.: `RecursiveCharacterTextSplitter`) | 4 |
| **SSE** (*Server-Sent Events*) | protocolo HTTP simples para o servidor enviar eventos em fluxo ao navegador; usado no streaming de tokens | 8 |
| **Token** | unidade de texto do modelo (pedaço de palavra); tudo é medido e cobrado em tokens | 0 |
| **Top-k** | os *k* resultados mais similares de uma busca | 1 |
| **Vector store** | banco que armazena vetores e faz busca por similaridade | 1, 5 |
