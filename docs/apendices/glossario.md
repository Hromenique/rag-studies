# Glossário

Termos em inglês são mantidos quando é assim que aparecem na documentação e no mercado.

| Termo | Definição | Módulo |
|---|---|---|
| **ACL** (*Access Control List*) | lista de quem pode acessar cada documento; em RAG, vira metadado do chunk usado como pré-filtro na busca |
| **Adaptive RAG** | padrão em que o sistema decide, antes de buscar, se precisa buscar e com quantos passos | 10 |
| **Advisor** | no Spring AI, interceptador em volta da chamada ao modelo; o RAG é feito por advisors como o `QuestionAnswerAdvisor` |
| **Agente** | sistema em que o LLM decide, em laço, quais ferramentas chamar e quando parar | 10 |
| **AI Service** | no LangChain4j, interface Java cuja implementação é gerada pela biblioteca, com prompt, memória, ferramentas e RAG configurados |
| **Alucinação** | conteúdo fluente e confiante que não é sustentado pelos fatos ou pelo contexto | 0 |
| **ANN** (*Approximate Nearest Neighbor*) | busca de vizinhos mais próximos que troca exatidão por velocidade (HNSW, IVF…) | 5 |
| **Bi-encoder** | modelo que codifica pergunta e documento separadamente em vetores; usado na recuperação | 2 |
| **Blue-green** (reindexação) | construir o índice novo ao lado do antigo e trocar o apontamento quando estiver pronto; necessário ao trocar o modelo de embedding |
| **BM25** | função de ranqueamento léxica clássica (por termos), base de buscadores como Elasticsearch | 2, 6 |
| **Cabeçalho de contexto** | prefixo com o caminho do chunk no documento (lei › capítulo › artigo), adicionado antes do embedding | 4 |
| **Cache semântico** | reaproveitar a resposta de uma pergunta parecida, por similaridade de embeddings; arriscado com perguntas que diferem em uma palavra |
| **Checkpointer** | componente do LangGraph que salva o estado do grafo a cada passo, por `thread_id`; dá memória às conversas | 8 |
| **Chunk** | pedaço de documento que é embeddado, recuperado e enviado ao LLM | 1, 4 |
| **Chunking** | estratégia de divisão de documentos em chunks | 4 |
| **ColPali** | recuperação de documentos pela imagem da página, com vários vetores por página e sem OCR | 11 |
| **Condensação da pergunta** (*condense question*) | reescrever a pergunta de acompanhamento como pergunta autônoma, usando o histórico, antes da busca | 8 |
| **Contextual Retrieval** | técnica da Anthropic: um LLM escreve um contexto curto para cada chunk, prefixado antes do embedding e do BM25 | 4 |
| **CRAG** (*Corrective RAG*) | avalia os documentos recuperados; se não servem, reescreve a consulta e busca na web | 10 |
| **Cross-encoder** | modelo que lê pergunta e documento juntos e dá um score; usado no reranking | 2, 6 |
| **efSearch** | parâmetro de busca do HNSW: tamanho da lista de candidatos; maior = mais recall e mais latência | 5 |
| **Embedding** | vetor denso que representa o significado de um texto | 2 |
| **Faithfulness** (fidelidade) | grau em que a resposta é sustentada pelo contexto recuperado | 0, 9 |
| **Fine-tuning** | ajuste dos pesos de um modelo com dados adicionais | 0 |
| **Golden set** | conjunto de perguntas com respostas e/ou fontes de referência para avaliação | 9 |
| **Grafo de conhecimento** | entidades como nós e relações como arestas, frequentemente em triplas (origem, relação, destino) | 11 |
| **GraphRAG** | RAG apoiado em grafo de conhecimento; o da Microsoft resume comunidades do grafo para perguntas globais | 11 |
| **Grounding** | ancorar a resposta do modelo em fontes fornecidas | 1, 7 |
| **Guardrail** | verificação programática antes ou depois do LLM (entrada, saída, ações) |
| **Hit rate@k** | fração das perguntas em que algum documento relevante aparece no top-*k* | 9 |
| **HNSW** | índice ANN baseado em grafos navegáveis em camadas; o mais usado em bancos vetoriais | 5 |
| **HyDE** | gerar uma resposta hipotética e buscar com o embedding dela, em vez do da pergunta | 6 |
| **Id por conteúdo** | id do chunk derivado do hash do seu texto; mantém o id estável quando outras partes do documento mudam |
| **Ingestão incremental** | atualizar o índice embeddando só os chunks novos ou alterados e removendo os que sumiram |
| **IVF** (*Inverted File*) | índice ANN que agrupa os vetores com k-means e visita só os `nprobe` grupos mais próximos | 5 |
| **Janela de contexto** | máximo de tokens que o modelo processa em uma chamada | 0 |
| **Late chunking** | embeddar o documento inteiro e só depois recortar os vetores por chunk | 4 |
| **LCEL** | LangChain Expression Language: composição de componentes com o operador `\|` | 3, 8 |
| **LLM-as-judge** | usar um LLM, com rubrica e referência, para dar nota às respostas de outro LLM | 9 |
| **Loader** | componente que lê um arquivo ou fonte e devolve `Document`s (texto + metadados) | 3 |
| **Lost in the middle** | modelos usam pior a informação no meio de contextos longos | 0, 7 |
| **Matryoshka** | embeddings treinados para que prefixos do vetor também sejam embeddings úteis | 2 |
| **MCP** (*Model Context Protocol*) | protocolo aberto para expor ferramentas, dados e prompts a qualquer cliente de LLM | 10 |
| **Meta-avaliação** | medir a qualidade do próprio avaliador (ex.: o juiz) com casos de resposta conhecida | 9 |
| **MMR** (*Maximal Marginal Relevance*) | seleção que equilibra relevância e diversidade entre os trechos recuperados | 6 |
| **MRR** (*Mean Reciprocal Rank*) | média de 1/posição do primeiro resultado relevante | 9 |
| **MTEB** | benchmark público de modelos de embedding | 2 |
| **Multi-hop** | pergunta cuja resposta exige juntar informações de dois ou mais documentos ligados | 10, 11 |
| **Multi-query** | um LLM reescreve a pergunta de várias formas; os resultados de cada busca são fundidos | 6 |
| **nDCG** | métrica de ranqueamento que dá peso decrescente às posições e normaliza pelo ranking ideal | 9 |
| **ONNX** | formato aberto de modelos de ML; permite rodar o mesmo modelo de embedding em Python, Java e JS |
| **OpenTelemetry** | padrão aberto de traces, métricas e logs; tem convenções semânticas para chamadas de IA generativa |
| **Overlap** (sobreposição) | trecho repetido entre chunks vizinhos para não perder frases na fronteira | 4 |
| **Parent-child** (*small-to-big*) | buscar em pedaços pequenos (filhos) e entregar ao LLM o trecho maior (pai) | 4 |
| **PII** (*Personally Identifiable Information*) | dado que identifica uma pessoa (CPF, e-mail, telefone); deve ser mascarado em logs e traces |
| **Portão de regressão** | etapa de CI que roda a avaliação e falha se uma métrica cair abaixo do limite | 9 |
| **Pós-filtro** | aplicar o filtro de metadados depois da busca ANN; pode devolver menos que *k* resultados | 5 |
| **PQ** (*Product Quantization*) | compressão de vetores em subvetores codificados por dicionários; reduz memória à custa de recall | 5 |
| **Pré-filtro** | aplicar o filtro de metadados dentro da busca, antes do top-k; é o jeito certo de fazer controle de acesso |
| **Precisão@k** | fração dos *k* trechos recuperados que são relevantes | 9 |
| **Prompt injection** | instruções maliciosas embutidas na entrada ou nos documentos recuperados | 12 |
| **Prompt injection indireta** | instrução maliciosa que chega ao modelo dentro de um documento recuperado, e não na pergunta do usuário |
| **Quantização** | representar vetores com menos bits (float16, int8, PQ, binária) | 2, 5 |
| **Quarentena** | marcar na ingestão os chunks suspeitos (por exemplo, com padrões de injeção) e excluí-los da busca |
| **RAG** | *Retrieval-Augmented Generation*: recuperar trechos relevantes e colocá-los no prompt do LLM | 1 |
| **ReAct** | padrão de agente que alterna raciocínio e ação (chamada de ferramenta) até responder | 10 |
| **Recall@k** | fração dos documentos relevantes que aparecem no top-*k* | 9 |
| **Recall@k (ANN)** | fração dos *k* vizinhos exatos que o índice aproximado encontrou | 5 |
| **Reranking** | reordenar os candidatos recuperados com um modelo mais preciso | 6 |
| **RRF** (*Reciprocal Rank Fusion*) | combinar rankings de buscas diferentes somando 1/(c + posição) | 6 |
| **Self-RAG** | o modelo critica a própria resposta (relevância, sustentação, utilidade) e refaz se preciso | 10 |
| **Similaridade de cosseno** | cosseno do ângulo entre dois vetores; com vetores normalizados, igual ao produto escalar | 2 |
| **Span** | uma etapa cronometrada dentro de um trace (busca, reranking, geração), com atributos |
| **Splitter** | componente que parte documentos em chunks (ex.: `RecursiveCharacterTextSplitter`) | 4 |
| **Spotlighting** | defesa contra injeção indireta que marca claramente no prompt o que é dado (delimitadores, codificação) |
| **SSE** (*Server-Sent Events*) | protocolo HTTP simples para o servidor enviar eventos em fluxo ao navegador; usado no streaming de tokens | 8 |
| **Text-to-SQL** | gerar uma consulta SQL a partir de uma pergunta e do esquema do banco | 11 |
| **Token** | unidade de texto do modelo (pedaço de palavra); tudo é medido e cobrado em tokens | 0 |
| **Tool calling** | o modelo devolve um pedido estruturado de chamada de ferramenta; o código executa e devolve o resultado | 10 |
| **Top-k** | os *k* resultados mais similares de uma busca | 1 |
| **Trace** | registro de tudo o que aconteceu numa requisição, composto de spans |
| **Vector store** | banco que armazena vetores e faz busca por similaridade | 1, 5 |
| **Workflow** (fluxo com decisões) | pipeline em que o código define o caminho e o LLM escolhe entre ramos previstos | 10 |
