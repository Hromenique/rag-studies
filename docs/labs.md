# Laboratórios

Todos os labs ficam em `labs/` e compartilham:

- **Corpus** (`datasets/corpus/`): LGPD (Lei 13.709/2018), Marco Civil da Internet (Lei 12.965/2014) e Lei de Acesso à Informação (Lei 12.527/2011). São textos reais em português, bem estruturados em artigos, e o tipo de documento sobre o qual empresas constroem RAG.
- **Golden set** (`datasets/golden/qa.jsonl`): perguntas com o(s) artigo(s) que as respondem e uma resposta de referência. É a régua para comparar técnicas entre os labs.

| Lab | Tema | Módulos | Status |
|---|---|---|---|
| [01](#lab-01-embeddings-playground) | Embeddings Playground | 2 | ✅ |
| [02](#lab-02-rag-do-zero) | RAG do zero (sem framework) | 1, 2, 7 | ✅ |
| 03 | O mesmo RAG com LangChain | 1, 3, 4 | 🔜 |
| 04 | Chunking lab | 4, 9 | 🔜 |
| 05 | Bancos vetoriais (Chroma × pgvector × Qdrant) | 5 | 🔜 |
| 06 | Recuperação avançada (híbrida, HyDE, rerank) | 6 | 🔜 |
| 07 | Avaliação (RAGAS, LLM-as-judge) | 9 | 🔜 |
| 08 | Chatbot RAG (LangGraph + API) | 7, 8 | 🔜 |
| 09 | RAG agêntico | 10 | 🔜 |
| 10 | GraphRAG (opcional) | 11 | 🔜 |
| 11 | RAG em Java (bônus) | 13 | 🔜 |
| 99 | Capstone | todos | 🔜 |

---

## Lab 01: Embeddings Playground

**Pasta:** `labs/01-embeddings-playground/` · **Custo:** zero (só modelos locais)

São sete experimentos curtos que transformam o módulo 2 em intuição:

1. **Heatmap de similaridade** entre 24 frases de 4 temas: os blocos na diagonal mostram que o significado vira geometria.
2. **Cosseno = produto escalar** com vetores normalizados, verificado numericamente.
3. **Prefixos `query:`/`passage:`** do E5: corretos, ausentes e invertidos, medidos em acurácia@1 e MRR.
4. **Calibração**: distribuição de scores de pares relevantes e irrelevantes. Por que não existe limiar universal.
5. **Projeção 2D** (PCA) dos embeddings.
6. **Truncamento**: prova de que o texto além da janela do modelo é ignorado.
7. **Comparação de modelos** (`--compare`): E5 small/base, MiniLM multilíngue e BGE-M3.

```bash
cd labs/01-embeddings-playground
uv run python playground.py
uv run python playground.py --compare   # baixa ~2,5 GB de modelos
```

!!! question "Desafios"
    - Adicione um 5º tema ao `data.py` com frases propositalmente ambíguas (ex.: "manga", "banco") e veja onde caem no heatmap.
    - Escreva 5 perguntas novas, de preferência difíceis (com negação, números ou siglas), e veja em quais os modelos erram.

---

## Lab 02: RAG do zero

**Pasta:** `labs/02-rag-do-zero/` · **Custo:** zero com Ollama (o padrão)

É um RAG completo **sem framework**, em ~400 linhas legíveis:

| Arquivo | Etapa do pipeline (módulo 1) |
|---|---|
| `documents.py` | carregar o corpus + chunking por parágrafos com sobreposição + metadados de artigo |
| `embeddings.py` | embeddings locais com prefixos E5 (+ um embedder falso para testes) |
| `index.py` | "banco vetorial" numpy: busca exata por produto escalar, persistência em disco |
| `prompt.py` | prompt de RAG com documentos em XML, regras de *grounding* e citação |
| `llm.py` | clientes Ollama (padrão) e Claude atrás de uma mesma interface `LLM` |
| `pipeline.py` | indexação e consulta ligadas, com tempos e citações extraídas |
| `cli.py` | `index`, `search`, `ask`, `chat`, `eval` |

```bash
cd labs/02-rag-do-zero
uv run rag02 index                                     # ~1 min na primeira vez
uv run rag02 search "posso pedir para apagarem meus dados?"
uv run rag02 ask "posso pedir para apagarem meus dados?" --show-context
uv run rag02 eval -v                                   # hit rate@5 e MRR no golden set
uv run --group dev pytest                              # testes (sem rede)
```

### Linha de base medida

Este é o resultado de `rag02 eval` com a configuração padrão: `multilingual-e5-small`, chunks de até 1.200 caracteres com 1 parágrafo de sobreposição, 152 chunks e 33 perguntas respondíveis do golden set.

| k | Hit rate@k | MRR@k |
|---|---|---|
| 1 | 54,5% | 0,545 |
| 3 | 81,8% | 0,662 |
| 5 | 93,9% | 0,689 |
| 10 | 97,0% | 0,693 |

Na leitura: em quase metade das perguntas o trecho certo **não** é o primeiro resultado, mas aparece no top-5 em 94% delas. É por isso que se mandam vários chunks ao LLM, e é esse o espaço que o reranking (módulo 6) tenta melhorar. Os labs seguintes comparam suas técnicas contra esta tabela.

### Três falhas reais (com `gemma3:4b`)

Estas saídas aconteceram de verdade ao rodar o lab. Cada uma ilustra um ponto de falha do [módulo 1](01-anatomia-rag/index.md#14-por-que-rag-falha-os-pontos-de-falha):

| Pergunta | O que aconteceu | Diagnóstico |
|---|---|---|
| "Por quanto tempo a operadora de internet guarda os registros da minha conexão?" | O `search` trouxe o art. 13 do Marco Civil (1 ano, registros de **conexão**) em 1º lugar, mas o modelo respondeu "6 meses", copiando o art. 15 (registros de **aplicações**), que também estava no contexto. | **Falha de geração** (*não extraído*): o trecho certo estava lá e o modelo pequeno escolheu o vizinho parecido. |
| "Posso pedir para uma empresa apagar meus dados?" | O chunk com o inciso VI do art. 18 ("eliminação dos dados") ficou de fora do top-5. O art. 18 foi partido em dois chunks, e o trecho dos incisos perdeu a frase de abertura "o titular tem direito a obter…". | **Falha de recuperação** causada pelo chunking: o pedaço perdeu o contexto que dava sentido a ele. É o problema que o módulo 4 ataca (cabeçalhos de contexto, *parent-child*, Contextual Retrieval). |
| "Qual é a multa por excesso de velocidade em rodovia?" | O modelo respondeu "Não encontrou a informação nos documentos". | **Acerto**: a regra 2 do prompt converteu uma pergunta fora do corpus em uma resposta honesta. |

Repare que só o primeiro caso exige um modelo melhor. O segundo não se resolve trocando o LLM: é preciso melhorar a recuperação.

!!! question "Desafios"
    1. Rode `eval` com `-k 1`, `3`, `5` e `10`. Como o hit rate cresce com *k*? Onde está o ponto de equilíbrio entre recall e tamanho de prompt?
    2. Reindexe com `--max-chars 400` e depois com `3000`. O que acontece com o `eval`? E com a qualidade das respostas no `ask`?
    3. Troque o modelo de embedding (`export RAG_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), reindexe e compare o `eval`.
    4. Pergunte algo que **não** está no corpus (ex.: "qual a multa por excesso de velocidade?") e confira se o modelo admite que não encontrou.
    5. Remova a regra 2 do `SYSTEM_PROMPT` e repita a pergunta anterior. O que muda?
    6. Compare modelos no Ollama (`RAG_LLM_MODEL=gemma3:1b`, `gemma3:12b`, `qwen3:8b`...) na pergunta sobre registros de conexão. A partir de que tamanho o modelo passa a escolher o artigo certo?
