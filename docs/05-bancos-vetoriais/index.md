# 5. Bancos vetoriais: busca aproximada, filtros e escolha

!!! abstract "Objetivos do módulo"
    - Entender por que a busca exata não escala e o que a busca aproximada (ANN) troca por velocidade.
    - Saber como funcionam HNSW, IVF e quantização (PQ, escalar, binária) e o que cada parâmetro controla.
    - Entender filtros de metadados e a armadilha do pós-filtro.
    - Escolher um banco vetorial com critério, e não por moda.

---

## 5.1 O que é um "banco vetorial"

Até aqui, a busca foi uma multiplicação de matriz em numpy (lab 02). Um **banco vetorial** faz a mesma pergunta, "quais os *k* vetores mais parecidos com este?", e acrescenta o que um banco de dados faz:

| Recurso | Por que importa no RAG |
|---|---|
| **Índice ANN** (HNSW, IVF, DiskANN…) | busca em milissegundos com milhões de vetores |
| **Persistência e CRUD** | inserir, atualizar e apagar chunks (ingestão incremental, módulo 3) |
| **Filtros de metadados** | "só documentos do cliente X", "só a LGPD", ACL |
| **Busca híbrida** (vetor + palavra-chave) | módulo 6 |
| **Multi-tenancy, replicação, backup** | produção (módulo 12) |

Há três famílias de produto, e a diferença entre elas é mais de **arquitetura** do que de algoritmo, porque quase todas usam HNSW por baixo:

- **Bibliotecas embutidas**: rodam no seu processo (FAISS, hnswlib, usearch; Chroma e LanceDB no modo embutido). Equivalem ao SQLite: zero infraestrutura.
- **Extensões de bancos que você já tem**: pgvector (PostgreSQL), Elasticsearch/OpenSearch, MongoDB Atlas, Redis. Os vetores ficam ao lado dos outros dados, com as mesmas transações, backups e permissões.
- **Bancos dedicados**: Qdrant, Weaviate, Milvus; e serviços gerenciados como Pinecone. Mais recursos de busca e escala horizontal, mais uma peça para operar.

## 5.2 Por que não busca exata?

A busca exata compara a pergunta com **todos** os N vetores de d dimensões: O(N·d). No lab 05, com 100 mil vetores de 384 dimensões, isso leva **7,4 ms por consulta** em um núcleo. Parece pouco, mas escala linearmente: 10 milhões de vetores levariam ~740 ms, e 100 consultas simultâneas multiplicam a CPU necessária.

A busca aproximada (*Approximate Nearest Neighbors*, ANN) troca um pouco de **recall** por muita **velocidade**. A métrica é o **recall@k**: dos k vizinhos verdadeiros (pela busca exata), quantos o índice encontrou.

!!! info "Recall do ANN × recall do RAG"
    O recall@10 deste módulo mede a fidelidade do índice à busca exata. Não é a mesma coisa que o hit rate dos módulos anteriores, que mede se o **chunk certo** foi encontrado. Um índice com recall@10 de 0,95 perde 1 a cada 20 vizinhos verdadeiros; se o chunk certo estava entre eles, o RAG erra. Na prática, recall@10 acima de 0,95 costuma ser imperceptível perto dos erros do embedding e do chunking.

## 5.3 HNSW: o grafo de camadas

O **HNSW** (*Hierarchical Navigable Small World*, Malkov & Yashunin, 2016) é o índice padrão de quase todos os bancos vetoriais. Para um dev Java, a analogia é a `ConcurrentSkipListMap`: uma **skip list** tem várias camadas de listas ligadas, a de cima com poucos elementos e "saltos longos", a de baixo com todos. A busca começa no topo e desce refinando. O HNSW faz o mesmo com **grafos de vizinhança** em vez de listas:

```mermaid
flowchart TB
    subgraph L2["Camada 2 (poucos nós, arestas longas)"]
      A2((A)) --- F2((F))
    end
    subgraph L1["Camada 1"]
      A1((A)) --- C1((C)) --- F1((F)) --- H1((H))
    end
    subgraph L0["Camada 0 (todos os nós, vizinhos próximos)"]
      A0((A)) --- B0((B)) --- C0((C)) --- D0((D)) --- E0((E)) --- F0((F)) --- G0((G)) --- H0((H))
      B0 --- D0
      E0 --- G0
    end
    A2 -.desce.-> A1
    F2 -.desce.-> F1
    F1 -.desce.-> F0
```

A busca é **gulosa**: em cada camada, anda para o vizinho mais próximo da pergunta até não melhorar mais, então desce de camada. Na camada 0, mantém uma lista dos `efSearch` melhores candidatos e explora os vizinhos deles.

| Parâmetro | O que controla | Efeito de aumentar |
|---|---|---|
| `M` | quantas arestas cada nó tem | mais recall e memória; construção mais lenta |
| `efConstruction` | esforço ao inserir (tamanho da lista de candidatos) | grafo melhor; construção mais lenta |
| `efSearch` (`ef`, `hnsw.ef_search`) | esforço por consulta | **mais recall e mais latência**: é o botão de ajuste em produção |

Pontos fracos: consome memória (vetores + arestas, tudo em RAM, no caso padrão); construção é cara; **remoções** deixam "buracos" no grafo e degradam a qualidade até uma reconstrução ou compactação.

## 5.4 IVF: agrupar e visitar poucos grupos

O **IVF** (*Inverted File*) roda k-means nos vetores e cria `nlist` grupos (regra prática: entre √N e 4√N). Cada vetor vai para a lista do centróide mais próximo. Na busca, compara a pergunta com os centróides e só visita os `nprobe` grupos mais próximos.

- Precisa de **treino** (o k-means) com uma amostra representativa; se os dados mudarem muito, os grupos ficam desbalanceados.
- `nprobe` é o botão de recall × latência, como o `efSearch` do HNSW.
- Ocupa quase só a memória dos vetores e combina bem com **compressão** e com disco.

## 5.5 Quantização: menos bytes por vetor

Um vetor de 384 dimensões em float32 ocupa 1.536 bytes; 1 bilhão deles, 1,5 TB. Quantizar troca precisão por memória:

| Técnica | Bytes por vetor (384 dims) | Ideia |
|---|---|---|
| float32 | 1.536 | original |
| float16 / bfloat16 | 768 | meia precisão; perda desprezível |
| escalar int8 | 384 | cada coordenada vira um inteiro de 8 bits |
| **PQ** (48 subvetores × 8 bits) | 48 | divide o vetor em 48 pedaços; cada pedaço vira o índice do centróide mais próximo num "dicionário" de 256 |
| binária | 48 | 1 bit por coordenada (o sinal); distância de Hamming |

A compressão agressiva (PQ, binária) derruba o recall. O remédio padrão é a **reordenação** (*rescoring*): busca, por exemplo, 10×k candidatos no índice comprimido e reordena só esses com os vetores originais (guardados em disco ou em memória mais barata). Qdrant, Milvus, Weaviate e Elasticsearch oferecem isso como opção (*oversampling* + *rescore*).

## 5.6 Experimento: recall × latência × memória

O lab 05 mede tudo isso com o FAISS em 100 mil vetores sintéticos de 384 dimensões, 500 consultas e um núcleo:

![Recall × latência](../assets/img/m05-recall-latencia.png)

| Índice | Configuração | recall@10 | ms/consulta | Construção | Memória |
|---|---|---|---|---|---|
| Flat (exato) | — | 1,000 | 7,36 | — | 147 MiB |
| HNSW | M=8, efSearch=64 | 0,882 | 0,15 | 20 s | 154 MiB |
| HNSW | M=32, efSearch=32 | 0,952 | 0,18 | 32 s | 172 MiB |
| HNSW | M=32, efSearch=64 | 0,990 | 0,29 | 32 s | 172 MiB |
| IVF | nlist=1264, nprobe=16 | 0,721 | 0,16 | 10 s | 149 MiB |
| IVF | nlist=1264, nprobe=64 | 0,966 | 0,51 | 10 s | 149 MiB |
| IVF-PQ | nprobe=64 | 0,491 | 0,18 | 18 s | **8 MiB** |
| IVF-PQ + reordenação exata | nprobe=64, 10×k candidatos | 0,939 | 0,23 | 18 s | 154 MiB |

O que tirar daqui:

- **HNSW é ~25× mais rápido que a busca exata com recall de 0,99** (M=32, efSearch=64). É por isso que é o padrão.
- **`M` maior desloca a curva inteira para cima**: com M=32, o mesmo recall sai com menos `efSearch`. Custa 12% a mais de memória e 60% a mais de tempo de construção.
- **IVF precisa de `nprobe` alto** para chegar ao recall do HNSW e fica mais lento nesse ponto; em troca, constrói em metade do tempo.
- **PQ comprime 20× e perde metade do recall.** A reordenação recupera quase tudo (0,94), mas precisa dos vetores originais por perto. Em produção, eles ficam em disco ou em memória mais barata, e só os comprimidos na RAM.

!!! warning "Por que dados sintéticos"
    O ANN só faz diferença com muitos vetores, e o nosso corpus tem 150 chunks. Os vetores do benchmark foram gerados com estrutura parecida com a de embeddings reais: agrupados por tópico e com dimensão intrínseca baixa. Vetores aleatórios puros em 384 dimensões dariam um resultado enganoso: quase todos ficariam à mesma distância, e "vizinho mais próximo" perderia o sentido. As **tendências** valem; os números absolutos dependem dos seus dados. Meça no seu corpus, ou use os conjuntos públicos do [ANN-Benchmarks](https://ann-benchmarks.com/).

## 5.7 Filtros de metadados e a armadilha do pós-filtro

Busca com filtro ("os 5 mais parecidos **entre os chunks da LAI**") parece trivial, mas colide com o índice. Há três jeitos de executar:

| Estratégia | Como | Problema |
|---|---|---|
| **Pré-filtro** | aplica o filtro e faz busca exata nos que sobraram | lento se o filtro deixa passar muitos |
| **Pós-filtro** | busca os k' vizinhos no índice e descarta os que não passam no filtro | se o filtro é seletivo, **sobram menos de k** (às vezes zero) |
| **Filtro durante a busca** | o índice percorre o grafo considerando o filtro | precisa de suporte do banco |

O lab 05 reproduz o problema no pgvector. A pergunta é sobre a LAI e o filtro pede só chunks do Marco Civil; com `hnsw.ef_search = 10`, o índice acha 10 candidatos, **todos da LAI**, e o filtro descarta todos:

```text
ef_search=10, iterative_scan=off          → pediu 10, voltaram 0
ef_search=10, iterative_scan=strict_order → pediu 10, voltaram 10
```

O pgvector 0.8 (2024) criou a **varredura iterativa** (`hnsw.iterative_scan`): o índice continua andando no grafo até completar o `LIMIT`. Na versão 1.0 (dezembro de 2026), usada no lab, ela já vem ligada por padrão (`strict_order`). Se você usa uma versão anterior, ligue-a explicitamente. Outros bancos resolvem de outros jeitos:

- **Qdrant** cria um índice de *payload* e arestas extras no grafo para os campos indexados (*filterable HNSW*). Um planejador escolhe entre percorrer o grafo com o filtro ou fazer busca exata no subconjunto, conforme a seletividade.
- **Weaviate** usa por padrão (desde a v1.34) a estratégia ACORN, que funciona bem mesmo quando o filtro tem pouca relação com a consulta.
- **Chroma** resolve o filtro `where` primeiro e passa os ids permitidos para a busca no índice.

!!! tip "Teste o seu filtro mais seletivo"
    Antes de ir para produção, rode uma consulta com o filtro mais restritivo que existe (o menor cliente, o documento mais raro) e confira se o número de resultados é o pedido. O bug do pós-filtro não dá erro: só devolve menos.

## 5.8 Os mesmos dados em três bancos

O lab 05 indexa os mesmos 152 chunks do lab 02 em Chroma, pgvector e Qdrant e confere o top-5 de todas as perguntas do golden set contra a busca exata. **Concordância de 100% nos três**, como esperado com tão poucos vetores. A diferença está na API:

=== "Chroma"

    ```python
    import chromadb

    client = chromadb.PersistentClient(path=".cache/chroma")     # embutido, persiste numa pasta
    col = client.create_collection("corpus", configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=ids, embeddings=vectors, documents=texts,
            metadatas=[{"doc_id": d} for d in doc_ids])

    res = col.query(query_embeddings=[q], n_results=5, where={"doc_id": "lai"})
    ```

=== "pgvector"

    ```sql
    CREATE EXTENSION vector;
    CREATE TABLE chunks (
        chunk_id  text PRIMARY KEY,
        doc_id    text NOT NULL,
        content   text NOT NULL,
        embedding vector(384) NOT NULL
    );
    -- crie o índice DEPOIS da carga inicial: é bem mais rápido
    CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

    SET hnsw.ef_search = 40;
    SELECT chunk_id, 1 - (embedding <=> $1) AS score     -- <=> é a distância de cosseno
    FROM chunks
    WHERE doc_id = 'lai'
    ORDER BY embedding <=> $1                            -- ORDER BY + LIMIT aciona o índice
    LIMIT 5;
    ```

=== "Qdrant"

    ```python
    from qdrant_client import QdrantClient, models

    client = QdrantClient(url="http://localhost:6333")
    client.create_collection("corpus",
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
    client.create_payload_index("corpus", "doc_id", models.PayloadSchemaType.KEYWORD)
    client.upsert("corpus", points=[models.PointStruct(id=i, vector=v, payload=p) for i, v, p in rows])

    res = client.query_points("corpus", query=q, limit=5, query_filter=models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value="lai"))]))
    ```

A versão pgvector chama atenção para um dev Java: o vetor é **só mais uma coluna**. JOIN com a tabela de permissões, transação junto com o resto do sistema, backup do mesmo jeito, Spring Data/JPA (com `hibernate-vector`) ou JDBC puro. Esse é o argumento mais forte a favor do pgvector.

## 5.9 Como escolher

| Situação | Recomendação |
|---|---|
| Protótipo, estudo, notebook | **Chroma** ou FAISS embutidos: zero infraestrutura |
| Já usa PostgreSQL e tem até alguns milhões de vetores | **pgvector**: menos uma peça; SQL, transações e permissões de graça |
| Já usa Elasticsearch/OpenSearch para busca textual | o kNN deles: híbrido nativo com BM25 |
| Precisa de filtros complexos, multi-tenancy e boa performance sem tunar Postgres | **Qdrant** ou **Weaviate** |
| Centenas de milhões a bilhões de vetores, GPU, índices em disco | **Milvus**, ou Postgres com `pgvectorscale` (DiskANN) |
| Não quer operar nada e aceita custo por uso | serviço gerenciado (Pinecone, Qdrant Cloud, Weaviate Cloud, Atlas, etc.) |

Critérios que pesam mais que benchmarks de fornecedor:

1. **O que o time já opera.** Um banco novo é backup, monitoramento, upgrade e plantão.
2. **Filtros e permissões.** Teste o seu filtro mais seletivo (5.7).
3. **Busca híbrida nativa** (módulo 6), se o seu domínio tem códigos, nomes e números.
4. **Atualizações e remoções frequentes**: como o banco lida com o grafo degradado?
5. **Custo de memória**: HNSW com float32 fica todo na RAM; quantização e disco mudam a conta.

!!! note "Escala, em números redondos"
    1 milhão de chunks × 384 dims × 4 bytes ≈ 1,5 GB de vetores, mais ~10% a 30% de grafo HNSW. Cabe com folga numa máquina comum. A maioria dos RAGs corporativos está nessa faixa; a escolha do banco raramente é o gargalo antes de dezenas de milhões de vetores.

## 5.10 Armadilhas comuns

- **Métrica incompatível com o modelo**: o índice criado com L2 e o modelo pensado para cosseno sem normalizar os vetores. Com vetores normalizados, tanto faz (módulo 2); sem normalizar, a ordenação muda.
- **Esquecer de criar o índice**: o pgvector sem índice faz busca exata em silêncio; funciona no teste e fica lento em produção. Confira com `EXPLAIN`.
- **Pós-filtro devolvendo menos que k** (5.7).
- **Trocar o modelo de embedding sem reindexar tudo**, ou misturar vetores de dois modelos na mesma coleção.
- **Tunar `efSearch` sem medir**: meça recall contra a busca exata numa amostra do seu tráfego.
- **Escolher pelo benchmark do fornecedor**: cada um escolhe o cenário em que ganha. Use o [ANN-Benchmarks](https://ann-benchmarks.com/) e, melhor, os seus dados.

!!! lab "Na prática"
    O [lab 05](../labs.md#lab-05-bancos-vetoriais) tem duas partes: `ann_bench.py` (o benchmark acima, ~2 minutos, sem Docker) e `compare_stores.py` (os três bancos e a armadilha do pós-filtro, com `docker compose up -d`).

## Autoavaliação

??? question "1. Qual parâmetro do HNSW você ajusta em produção para trocar latência por recall, e por que esse?"
    O `efSearch` (`hnsw.ef_search` no pgvector, `ef` no Qdrant). Ele vale por consulta e não exige reconstruir o índice; `M` e `efConstruction` só mudam reconstruindo o grafo.

??? question "2. O que é a armadilha do pós-filtro e como os bancos a evitam?"
    O índice acha os k' vizinhos mais próximos e só depois aplica o filtro; se poucos deles passam no filtro, voltam menos de k resultados (até zero). Os bancos evitam com varredura iterativa (pgvector 0.8+), filtro durante a busca no grafo (Qdrant, Weaviate com ACORN) ou pré-filtro com busca exata quando o subconjunto é pequeno.

??? question "3. Por que o IVF-PQ teve recall de 0,49, e como chegou a 0,94?"
    O PQ comprime cada vetor de 1.536 para 48 bytes, e as distâncias calculadas sobre os vetores comprimidos são aproximadas, o que embaralha a ordem dos vizinhos próximos. A reordenação busca 10× mais candidatos no índice comprimido e recalcula a distância exata só para eles, com os vetores originais.

??? question "4. Quando o pgvector é uma escolha melhor que um banco vetorial dedicado?"
    Quando o time já opera PostgreSQL e o volume está na faixa de até alguns milhões de vetores: os vetores ficam ao lado dos dados de negócio, com JOINs (inclusive com permissões), transações, backup e ferramentas que o time já conhece.

??? question "5. Quantos bytes ocupam 10 milhões de vetores de 768 dimensões em float32? E com quantização binária?"
    10M × 768 × 4 ≈ 30,7 GB em float32. Com binária (1 bit por dimensão): 10M × 96 bytes ≈ 0,96 GB. Sem contar o índice e, no caso binário, sem contar os originais para a reordenação.

## Referências

- Malkov & Yashunin (2016). [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320).
- Jégou, Douze & Schmid (2011). [Product Quantization for Nearest Neighbor Search](https://inria.hal.science/inria-00514462/document).
- Douze et al. (2024). [The Faiss library](https://arxiv.org/abs/2401.08281).
- Subramanya et al. (2019). [DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node](https://proceedings.neurips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html).
- Aumüller, Bernhardsson & Faithfull. [ANN-Benchmarks](https://ann-benchmarks.com/).
- pgvector. [README](https://github.com/pgvector/pgvector) — índices, `iterative_scan`, tuning.
- Qdrant. [Filtering](https://qdrant.tech/documentation/concepts/filtering/) e [Indexing](https://qdrant.tech/documentation/concepts/indexing/).
- Pinecone. [Hierarchical Navigable Small Worlds (HNSW)](https://www.pinecone.io/learn/series/faiss/hnsw/) — capítulo da série gratuita *Faiss: The Missing Manual*, ótima introdução visual.
