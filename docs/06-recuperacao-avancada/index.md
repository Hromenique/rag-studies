# 6. Recuperação avançada: híbrida, reranking e transformação de consulta

!!! abstract "Objetivos do módulo"
    - Entender as limitações da busca densa e o que a busca léxica (BM25) cobre.
    - Combinar rankings com Reciprocal Rank Fusion e saber quando a fusão ajuda ou atrapalha.
    - Usar reranking com cross-encoders, a técnica de maior retorno na maioria dos RAGs.
    - Conhecer as transformações de consulta (multi-query, HyDE, step-back, decomposição, roteamento) e o custo de cada uma.

---

## 6.1 Onde a busca densa falha

A busca por embeddings (módulos 2 e 5) captura **significado**: acha "retirar meu consentimento" quando o texto diz "revogação do consentimento". Mas falha em três situações recorrentes:

| Situação | Exemplo | Por quê |
|---|---|---|
| **Termos exatos, códigos, números** | "art. 52", "55-J", "ultrassecreta 25 anos" | o embedding resume o sentido; um número a mais ou a menos mal mexe no vetor |
| **Termos raros ou de domínio** | "pseudonimização", nome de produto, sigla interna | o modelo pode nunca ter visto o termo e o representa mal |
| **Vocabulário diferente** entre pergunta e documento | "apagar meus dados" × "eliminação dos dados pessoais" | o embedding costuma acertar, mas nem sempre, e o trecho certo cai algumas posições |

E há uma falha de **ordem**: o artigo certo está no top-5, mas não em 1º (no lab 02, hit@5 de 94% e hit@1 de 55%). Para o LLM, posição importa (módulo 7).

O módulo ataca esses problemas em três frentes:

```mermaid
flowchart LR
    Q["pergunta"] --> T["1. transformar a consulta<br/>multi-query, HyDE,<br/>step-back, decomposição"]
    T --> R["2. buscar de mais de um jeito<br/>denso + BM25 → RRF"]
    R --> K["3. reordenar<br/>cross-encoder"]
    K --> L["top-k para o LLM"]
```

## 6.2 BM25: a busca por palavras

O **BM25** (Robertson & Zaragoza, 2009) é a função de ranqueamento de buscadores como Lucene, Elasticsearch e OpenSearch. Ele pontua um documento somando, para cada termo da consulta presente no documento:

$$
\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{tf(t, D)\,(k_1 + 1)}{tf(t, D) + k_1 \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}
$$

- **IDF** (raridade): termos raros ("pseudonimização") valem muito; termos comuns ("dados") valem pouco.
- **Saturação do tf** (`k1`, tipicamente 1,2 a 2): a décima ocorrência vale bem menos que a primeira.
- **Normalização por tamanho** (`b`, tipicamente 0,75): documentos longos não ganham só por terem mais palavras.

O lab 06 implementa o BM25 em ~40 linhas (`lexical.py`) para você ver que não há mágica. A parte difícil é a **tokenização**: minúsculas, remover acentos, stopwords ("de", "a", "que") e reduzir palavras ao radical (*stemming*: "dados" → "dado"). Para português, use um stemmer de verdade (RSLP, Snowball) ou o analisador `portuguese` do Elasticsearch/OpenSearch/Postgres.

!!! note "Vetores esparsos aprendidos"
    Modelos como **SPLADE** e o modo esparso do **BGE-M3** (módulo 2) geram vetores esparsos parecidos com os do BM25, mas aprendidos: expandem a consulta com sinônimos ("apagar" ativa "eliminação"). Ficam entre o léxico e o denso, e Qdrant, Weaviate, Milvus e Elasticsearch os suportam.

## 6.3 Busca híbrida e Reciprocal Rank Fusion

Busca híbrida = rodar densa e léxica e **fundir** os rankings. O problema é que os scores não são comparáveis: cosseno vai de 0 a 1; BM25, de 0 a 20 ou 30, dependendo do corpus. Normalizar e somar (por exemplo, `0,7 × denso + 0,3 × BM25`) funciona, mas é sensível à escala.

O **Reciprocal Rank Fusion** (Cormack et al., 2009) ignora os scores e usa só as **posições**:

$$
\text{RRF}(d) = \sum_{r \in \text{rankings}} \frac{1}{k + \text{posição}_r(d)}, \qquad k = 60
$$

Um documento que aparece bem nas duas listas sobe; um que aparece muito bem numa só também fica alto. É simples, sem parâmetros para ajustar e o padrão de Elasticsearch, OpenSearch, Qdrant, Weaviate, Azure AI Search e outros.

```python
def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    score = {}
    for ranking in rankings:
        for pos, doc in enumerate(ranking, 1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + pos)
    return sorted(score, key=score.get, reverse=True)
```

!!! warning "A fusão pode piorar"
    O RRF dá peso igual às duas listas. Se uma delas é bem pior que a outra **naquele tipo de pergunta**, a fusão puxa o resultado para baixo. É o que acontece no lab 06 com as perguntas do golden set: o BM25 sozinho tem MRR de 0,39 (as perguntas usam palavras de cidadão, e a lei usa outras), e o híbrido fica **abaixo** da busca densa. Nas consultas lexicais, o híbrido é o melhor. Meça nos **seus** tipos de pergunta e, se necessário, dê pesos diferentes às listas ou roteie (6.6).

## 6.4 Reranking com cross-encoders

O bi-encoder (o modelo de embedding) codifica pergunta e documento **separadamente**: rápido, mas sem interação entre os dois textos. O **cross-encoder** lê os dois **juntos** e dá um score de relevância (módulo 2). É muito mais preciso e muito mais caro: não dá para pré-computar.

O padrão é o funil:

```mermaid
flowchart LR
    A["corpus<br/>(milhões)"] -->|"bi-encoder / BM25<br/>rápido, aproximado"| B["top-20 a top-100<br/>candidatos"]
    B -->|"cross-encoder<br/>lento, preciso"| C["top-3 a top-5<br/>para o LLM"]
```

Opções de reranker:

| Reranker | Tipo | Observações |
|---|---|---|
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | open source, 118M parâmetros | multilíngue (treinado no mMARCO, que inclui português); roda bem em CPU; usado no lab 06 |
| `BAAI/bge-reranker-v2-m3` | open source, 568M | multilíngue, mais preciso; mais lento em CPU (`--bge` no lab) |
| Cohere Rerank, Voyage rerank, Jina reranker | API paga | sem infraestrutura; custo por consulta |
| LLM como reranker (*listwise*) | qualquer LLM | o LLM ordena os candidatos; caro, mas flexível (pode considerar instruções) |

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
candidates = dense_search(question, k=20)
scores = reranker.predict([(question, c.text) for c in candidates])
top5 = [c for _, c in sorted(zip(scores, candidates), key=lambda p: -p[0])][:5]
```

O custo é de latência: no lab 06, reordenar 20 candidatos leva ~1,4 s por pergunta em CPU (com GPU, dezenas de milissegundos). Em troca, é a técnica com maior ganho medido no lab, e a que aparece em quase todo relato de RAG em produção, inclusive no Contextual Retrieval da Anthropic (módulo 4), em que o reranking leva a redução de falhas de 49% para 67%.

## 6.5 Transformações de consulta

Em vez de mudar como buscamos, mudamos **o que** buscamos. Todas usam um LLM antes da busca: custam uma chamada a mais por pergunta.

| Técnica | O que faz | Bom para |
|---|---|---|
| **Multi-query** | o LLM reescreve a pergunta de 3 a 5 jeitos; busca com cada um e funde (RRF) | perguntas vagas ou com vocabulário diferente do corpus |
| **HyDE** (Gao et al., 2022) | o LLM escreve uma **resposta hipotética**; busca com o embedding dela | quando respostas se parecem mais com os documentos que as perguntas |
| **Step-back** (Zheng et al., 2023) | o LLM gera uma pergunta mais geral ("quais as regras de prazos de guarda?") e busca as duas | perguntas específicas que dependem de um princípio geral |
| **Decomposição** | quebra "compare X e Y" em "o que diz X?" e "o que diz Y?" | perguntas compostas, *multi-hop* |
| **Self-query** | o LLM extrai filtros de metadados da pergunta ("na LAI…" → `doc_id = lai`) | corpus com metadados úteis |
| **Roteamento** | um classificador (LLM ou regra) escolhe o índice, a técnica ou a fonte | vários corpora, ou tipos de pergunta muito diferentes |

O HyDE do lab 06, com o `gemma3:4b`, para "Posso pedir para uma empresa apagar meus dados?":

> O titular do presente artigo estabelece que o titular de dados possui o direito de solicitar à empresa responsável pelo tratamento, a exclusão definitiva de seus dados pessoais, desde que não haja impedimento legal ou contratual. [...] Caso a exclusão não seja realizada dentro do prazo de **30 dias**, [...]

O texto tem o vocabulário certo (titular, tratamento, dados pessoais) e um fato inventado (30 dias). Para a **busca**, o fato inventado pouco importa: o que conta é o vocabulário. Mas esse texto **nunca** pode chegar ao usuário nem ao prompt de geração.

## 6.6 MMR: diversidade no top-k

Quando há sobreposição entre chunks ou documentos quase duplicados, o top-5 pode trazer cinco versões do mesmo trecho. O **Maximal Marginal Relevance** (Carbonell & Goldstein, 1998) escolhe os resultados um a um, equilibrando relevância e novidade:

$$
\text{MMR} = \arg\max_{d \notin S} \Big[ \lambda \cdot \text{sim}(q, d) - (1 - \lambda) \max_{s \in S} \text{sim}(d, s) \Big]
$$

Com λ = 1, é a busca normal; λ menor troca relevância por diversidade. O LangChain oferece `search_type="mmr"` nos retrievers. O hit rate não captura o efeito (ele só pergunta se o certo veio), por isso o lab 06 testa o MMR em `tests/`, mas não no ranking.

## 6.7 Experimento: as técnicas no mesmo golden set

O lab 06 parte dos mesmos 152 chunks e do mesmo modelo de embedding do lab 02 e mede dois conjuntos:

- **golden**: as 33 perguntas respondíveis, em linguagem de cidadão;
- **lexical**: 12 consultas com números de artigo, siglas e termos exatos ("art. 52 da LGPD", "pseudonimização", "competências da ANPD").

![MRR@5 por técnica](../assets/img/m06-tecnicas.png)

| Técnica | golden hit@1 | golden hit@5 | golden MRR@5 | lexical hit@1 | lexical hit@5 | lexical MRR@5 | Custo por pergunta (CPU) |
|---|---|---|---|---|---|---|---|
| denso (linha de base) | 54,5% | 93,9% | 0,689 | 75,0% | 91,7% | 0,833 | ~40 ms |
| BM25 | 27,3% | 63,6% | 0,390 | 50,0% | 91,7% | 0,667 | < 1 ms |
| híbrido (RRF) | 45,5% | 78,8% | 0,589 | **83,3%** | **100%** | **0,903** | ~40 ms |
| denso + rerank | **66,7%** | **93,9%** | **0,788** | **83,3%** | **100%** | 0,892 | ~1,4 s |
| híbrido + rerank | 57,6% | 90,9% | 0,723 | 75,0% | 100% | 0,836 | ~1,9 s |
| multi-query (prompt v1) | 30,3% | 60,6% | 0,420 | 25,0% | 50,0% | 0,336 | 1 chamada de LLM (~12 s) |
| multi-query (prompt v2) | 57,6% | 84,8% | 0,671 | 66,7% | 100% | 0,794 | 1 chamada de LLM (~12 s) |
| HyDE | 60,6% | 93,9% | 0,733 | 66,7% | 91,7% | 0,771 | 1 chamada de LLM (~12 s) |

O que os números dizem:

**1. O reranking é o grande ganho, nos dois conjuntos.** O hit@1 do golden set sobe de 55% para 67% e o MRR de 0,69 para 0,79, sem perder nada no hit@5. É a recomendação mais segura do módulo.

**2. A busca híbrida depende do tipo de pergunta.** Nas consultas lexicais, é a melhor técnica (MRR 0,90, hit@5 de 100%). Nas perguntas de cidadão, **piora** a linha de base (0,59), porque o BM25 é fraco nelas: "apagar meus dados" não tem palavra em comum com "eliminação dos dados pessoais". Somar o reranker ao híbrido não supera o denso + rerank no golden set: o reranker só reordena os 20 candidatos, e o híbrido entrega candidatos piores.

**3. O prompt da transformação de consulta importa mais que a técnica.** A primeira versão do prompt de multi-query sugeria ao modelo "use o vocabulário da lei, por exemplo *titular*, *controlador*, *provedor de aplicações*, *órgãos e entidades públicas*". O `gemma3:4b` enfiou esses exemplos em **todas** as reescritas:

> "art. 52 da LGPD" → "O provedor de aplicações, ao fornecer acesso aos dados, deve observar as diretrizes da LGPD."

A busca foi parar em artigos do Marco Civil e da LAI, e o MRR desabou para 0,42. A versão 2 ("mantenha exatamente o mesmo assunto, não acrescente leis nem condições, mantenha números e siglas") produz reescritas fiéis ("Qual o disposto no artigo 52 da Lei Geral de Proteção de Dados?") e recupera o nível da linha de base, sem superá-lo. Lição: **exemplos no prompt vazam**, especialmente em modelos pequenos; leia as saídas intermediárias do LLM, não só a métrica final.

**4. O HyDE ajuda nas perguntas de cidadão e atrapalha nas lexicais.** A resposta hipotética "traduz" a pergunta leiga para o vocabulário da lei (MRR 0,73 no golden), mas, numa consulta como "art. 52 da LGPD", o texto inventado dilui o número do artigo (0,77 contra 0,83).

**5. Técnicas com LLM custam caro em latência.** Cada uma soma uma chamada de LLM por pergunta (~12 s com o `gemma3:4b` em CPU; menos de 1 s com um modelo rápido via API ou GPU). O reranker dá mais ganho por bem menos tempo.

!!! warning "Amostra pequena"
    São 33 + 12 perguntas: no golden set, cada pergunta vale 3 pontos percentuais; no lexical, 8. As conclusões 1, 2 e 3 têm diferenças grandes e são robustas; a diferença entre HyDE e multi-query v2, ou entre híbrido + rerank e denso + rerank, poderia mudar com outro conjunto.

## 6.8 Uma ordem para adotar as técnicas

1. **Meça a linha de base** (hit@k, MRR) com um golden set que tenha os tipos de pergunta reais (módulo 9).
2. **Reranking** sobre os top-20 da busca atual. É o maior ganho por esforço na maioria dos casos.
3. **Híbrida**, se o seu domínio tem códigos, nomes, números ou siglas, e **meça por tipo de pergunta**.
4. **Ingestão e chunking** (módulos 3 e 4): muitas vezes o "problema de busca" é um chunk sem contexto.
5. **Transformações de consulta com LLM** só para falhas específicas que elas resolvem (perguntas compostas, filtros implícitos), e preferencialmente com um modelo rápido.

## 6.9 Armadilhas comuns

- **Adotar a técnica da moda sem medir**: no lab 06, a busca híbrida piora as perguntas do golden set, e o multi-query com o primeiro prompt piora tudo.
- **Medir só com perguntas de um tipo**: o híbrido perde no golden e ganha no lexical. Um golden set só com perguntas "de cidadão" esconderia o ganho; um só com consultas lexicais esconderia a perda.
- **Rerankear poucos candidatos**: o reranker só reordena; se o certo não está entre os 20, ele não aparece.
- **Esquecer a latência**: cada chamada de LLM antes da busca soma segundos; o reranker em CPU soma ~1 s.
- **Tokenização ruim no BM25**: sem remover acentos e sem stemming, "eliminação" não casa com "eliminacao" nem "dados" com "dado".

!!! lab "Na prática"
    O [lab 06](../labs.md#lab-06-recuperacao-avancada) roda tudo com `uv run python run.py` (as respostas do LLM ficam em cache).

## Autoavaliação

??? question "1. Por que o RRF usa posições em vez de scores?"
    Porque scores de métodos diferentes não são comparáveis (cosseno de 0 a 1, BM25 sem limite fixo e dependente do corpus). As posições estão sempre na mesma escala, então a fusão funciona sem normalizar nem ajustar pesos.

??? question "2. No lab 06, a busca híbrida piorou o golden set e melhorou o lexical. Como explicar?"
    O RRF dá peso igual às duas listas. Nas perguntas em linguagem de cidadão, o BM25 é fraco (o vocabulário da pergunta não é o da lei) e puxa a fusão para baixo. Nas consultas com termos exatos e números, o BM25 é forte e complementa a busca densa.

??? question "3. Por que o reranker não pode substituir a busca inicial?"
    Porque o cross-encoder precisa processar cada par (pergunta, documento) na hora da consulta; com milhares ou milhões de documentos, seria lento demais. Ele só é viável sobre poucos candidatos (20 a 100) trazidos por um método rápido.

??? question "4. O HyDE gera uma resposta com um fato inventado. Por que isso não estraga a busca?"
    Porque a busca usa o embedding do texto, que captura vocabulário e assunto; um número errado muda pouco o vetor. O texto hipotético só serve para chegar perto dos documentos certos e é descartado depois, sem ir para o usuário.

??? question "5. Em que ordem você adotaria as técnicas deste módulo num RAG existente?"
    Medir a linha de base; reranking sobre os candidatos atuais; híbrida se houver termos exatos (medindo por tipo de pergunta); revisar ingestão e chunking; transformações de consulta com LLM só para falhas que elas resolvem.

## Referências

- Robertson & Zaragoza (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf).
- Cormack, Clarke & Büttcher (2009). [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).
- Nogueira & Cho (2019). [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085).
- Bonifacio et al. (2021). [mMARCO: A Multilingual Version of the MS MARCO Passage Ranking Dataset](https://arxiv.org/abs/2108.13897).
- Gao et al. (2022). [Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/abs/2212.10496).
- Zheng et al. (2023). [Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models](https://arxiv.org/abs/2310.06117).
- Formal et al. (2021). [SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking](https://arxiv.org/abs/2107.05720).
- Carbonell & Goldstein (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf).
- Sentence-Transformers. [Retrieve & Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html).
