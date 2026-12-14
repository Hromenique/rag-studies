# 4. Chunking: em que pedaços partir os documentos

!!! abstract "Objetivos do módulo"
    - Entender a tensão central do chunking: **precisão da busca** × **contexto para o LLM**.
    - Conhecer as estratégias (fixa, recursiva, por estrutura, semântica, parent-child, proposições, *late chunking*, *Contextual Retrieval*) e o que cada uma resolve.
    - Ler com senso crítico uma comparação medida, inclusive as armadilhas da própria métrica.
    - Escolher e calibrar uma estratégia para o seu corpus.

---

## 4.1 Por que partir, e por que é difícil

Partimos os documentos por três motivos:

1. **O modelo de embedding tem janela máxima** (512 tokens no e5-small) e trunca o resto (módulo 2).
2. **Um vetor representa a média do texto.** Um chunk de 10 páginas sobre 30 assuntos vira um vetor "morno", parecido com tudo e com nada. Chunks menores têm vetores mais focados.
3. **O LLM recebe só o que for recuperado.** Chunks enxutos cabem mais no contexto, custam menos e diluem menos a informação relevante (*lost in the middle*, módulo 7).

O problema é que o motivo 2 empurra para chunks **pequenos** e o LLM precisa de **contexto** para responder:

```mermaid
flowchart LR
    subgraph P["Chunks pequenos"]
      P1["✔ vetor focado, busca precisa"]
      P2["✔ contexto barato"]
      P3["✘ pedaço perde o sentido<br/>('II - eliminação dos dados'... de quê?)"]
    end
    subgraph G["Chunks grandes"]
      G1["✔ contexto completo"]
      G2["✘ vetor 'morno', busca imprecisa"]
      G3["✘ mais tokens, mais ruído"]
    end
```

Quase todas as técnicas avançadas deste módulo são jeitos de **escapar desse dilema**: buscar com uma representação pequena e focada, mas entregar ao LLM um texto maior e com sentido.

!!! example "O caso real do lab 02"
    A pergunta "Posso pedir para uma empresa apagar meus dados?" falhou na recuperação. O art. 18 da LGPD foi partido em dois chunks, e o pedaço com "VI - eliminação dos dados pessoais tratados com o consentimento do titular" perdeu a frase de abertura "O titular dos dados pessoais tem direito a obter do controlador…". Sozinho, o inciso não diz **quem** tem o direito nem **de quem** obtê-lo.

## 4.2 Tamanho e sobreposição

- **Meça em tokens, não em caracteres**, quando o limite que importa é a janela do modelo. Em português, 1 token ≈ 4 caracteres no tokenizador do e5 (o lab 02 tem chunks de até ~1.200 caracteres, ~310 tokens).
- **Ponto de partida comum: 200 a 500 tokens**, com 10% a 20% de sobreposição. É um chute educado, não uma lei: o certo depende de quão longas são as "unidades de sentido" do seu corpus e de quão específicas são as perguntas.
- **Sobreposição** (*overlap*) repete o fim de um chunk no começo do próximo, para que uma frase cortada na fronteira exista inteira em algum lugar. Custa índice maior e chunks quase repetidos no top-k.

## 4.3 As estratégias

### Tamanho fixo

Corta a cada N caracteres (ou tokens), ignorando tudo. É o *baseline*: simples, previsível, e corta palavras e frases ao meio.

### Recursivo

O `RecursiveCharacterTextSplitter` do LangChain é o padrão de fato. Ele tenta o separador mais forte primeiro (`"\n\n"`, parágrafo) e só desce para os mais fracos (`"\n"`, `". "`, `" "`, `""`) quando o pedaço ainda passa do limite:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200, chunk_overlap=200,
    separators=["\n\n", "\n", ". ", "; ", " ", ""],
    add_start_index=True,  # guarda onde o chunk começa: útil para metadados
)
chunks = splitter.split_documents(docs)
```

### Por estrutura

Usa a estrutura do documento como fronteira: títulos de Markdown (`MarkdownHeaderTextSplitter`), tags HTML, funções e classes em código (splitters por linguagem, ou pela AST), **artigos** em texto legal. A unidade de sentido do autor costuma ser a melhor unidade de chunk. Seções muito longas ainda precisam ser subdivididas.

### Cabeçalho de contexto

Um truque barato que resolve o caso do art. 18: **prefixar cada chunk com o "caminho" até ele** e, nos pedaços de continuação, com a frase de abertura da seção:

```text
[LGPD › CAPÍTULO III — DOS DIREITOS DO TITULAR › Art. 18 (continuação) — Art. 18. O titular dos dados
pessoais tem direito a obter do controlador, em relação aos dados do titular por ele tratados, a
qualquer momento e mediante requisição:]
VI - eliminação dos dados pessoais tratados com o consentimento do titular, exceto nas hipóteses...
```

O cabeçalho entra no embedding (e pode ou não ir para o LLM). Custa alguns tokens por chunk e nenhuma chamada de LLM.

### Semântico

Embedda cada frase ou parágrafo e corta onde a similaridade entre vizinhos cai (o assunto mudou). Popularizado por Greg Kamradt ("5 Levels of Text Splitting") e disponível no LangChain (`SemanticChunker`, no pacote `langchain-experimental`) e no LlamaIndex. Promete fronteiras "naturais", mas custa um embedding por frase na indexação, e os estudos independentes mostram ganho inconsistente.

### Parent-child (small-to-big)

Indexa **filhos** pequenos (frases, parágrafos) e, quando um filho é recuperado, entrega ao LLM o **pai** (a seção ou o artigo inteiro). Variantes: *sentence window* (entrega a frase com N frases em volta) e *auto-merging* (se vários filhos do mesmo pai vêm no top-k, troca todos pelo pai), ambas no LlamaIndex; o `ParentDocumentRetriever` no LangChain.

```mermaid
flowchart LR
    Q["pergunta"] --> S["busca nos filhos<br/>(pequenos, focados)"]
    S --> F1["filho 18.3"] & F2["filho 18.6"]
    F1 & F2 --> D["deduplica por pai"]
    D --> P["entrega o pai:<br/>Art. 18 inteiro"]
    P --> L["LLM"]
```

### Proposições

Usa um LLM para reescrever o texto em **proposições**: afirmações atômicas e autocontidas ("O titular dos dados pessoais tem direito de obter do controlador a eliminação dos dados tratados com consentimento"). Chen et al. (2023, *Dense X Retrieval*) mostraram ganhos de recuperação sobre passagens e frases. O custo é uma chamada de LLM por trecho na indexação, e o risco é o LLM distorcer o texto.

### Late chunking

Inverte a ordem: passa o **documento inteiro** por um modelo de embedding de janela longa (8 mil tokens ou mais) e só **depois** recorta os vetores de cada token em chunks, fazendo a média por chunk (*mean pooling*). Cada vetor de chunk "viu" o documento todo durante a atenção. Proposto pela Jina AI (Günther et al., 2024). Exige um modelo de janela longa e acesso aos vetores por token.

### Contextual Retrieval (Anthropic)

A versão "com LLM" do cabeçalho de contexto, publicada pela Anthropic em setembro de 2024. Para cada chunk, um LLM recebe o documento inteiro e o chunk e escreve 50 a 100 tokens de contexto, que são prefixados ao chunk **antes** do embedding e do índice BM25:

```text
<document>
{{DOCUMENTO INTEIRO}}
</document>
Aqui está o trecho que queremos situar dentro do documento:
<chunk>
{{CHUNK}}
</chunk>
Escreva um contexto curto e sucinto para situar este trecho dentro do documento, com o objetivo
de melhorar a recuperação do trecho em buscas. Responda apenas com o contexto e nada mais.
```

Resultados relatados pela Anthropic (top-20, vários corpora): a taxa de falha de recuperação caiu **35%** com *contextual embeddings*, **49%** somando BM25 contextual e **67%** somando também *reranking* (módulo 6). O custo é uma chamada de LLM por chunk; com *prompt caching* (o documento fica em cache entre os chunks dele), a Anthropic estimou US$ 1,02 por milhão de tokens de documento, com o Claude 3 Haiku da época.

!!! tip "Com Ollama, sem custo de API"
    Contextual Retrieval funciona com modelos locais: o `gemma3:4b` escreve contextos razoáveis. O gargalo é o tempo: na nossa máquina só com CPU, ~150 chunks × ~30 s ≈ 75 minutos. É um bom desafio para rodar em uma máquina com GPU (veja o lab 04).

## 4.4 Experimento: sete estratégias no mesmo golden set

O lab 04 indexa o corpus com cada estratégia, usando o mesmo modelo (e5-small), busca exata e as 33 perguntas respondíveis do golden set. Um acerto é o top-k conter um chunk do artigo esperado.

![Chunking: qualidade × tamanho do contexto](../assets/img/m04-chunking.png)

| Estratégia | Chunks | Tokens/chunk | Artigos/chunk | hit@1 | hit@5 | MRR@5 | Tokens no contexto (top-5) |
|---|---|---|---|---|---|---|---|
| fixo-500 (50 de overlap) | 312 | 110 | 1,57 | 51,5% | 84,8% | 0,658 | 544 |
| fixo-1200 (120) | 131 | 262 | 2,36 | 51,5% | **97,0%** | 0,701 | 1.303 |
| recursivo-1200 (200) | 142 | 238 | 2,11 | **57,6%** | 90,9% | **0,706** | 1.195 |
| semântico (percentil 85) | 206 | 149 | 1,50 | 42,4% | 87,9% | 0,581 | 1.188 |
| por artigo | 216 | 138 | 1,00 | 39,4% | 90,9% | 0,598 | 980 |
| artigo + cabeçalho de contexto | 216 | 185 | 1,00 | 51,5% | 87,9% | 0,642 | 1.041 |
| parent-child (filhos de 350 car.) | 532 | 129 | 1,00 | 51,5% | 84,8% | 0,621 | 1.480 |

### Como ler esta tabela (e como não ler)

**1. Chunks maiores "acertam" mais por cobrirem mais artigos.** Um chunk do fixo-1200 cobre em média 2,4 artigos; um chunk "por artigo", exatamente 1. Se a pergunta é sobre o art. 18 e o chunk recuperado contém os arts. 17, 18 e 19, conta como acerto. Por isso o hit@5 de 97% do fixo-1200 não quer dizer que ele seja o melhor: é parcialmente um efeito da métrica. A coluna "artigos/chunk" está na tabela para lembrar disso. Uma métrica justa precisa comparar estratégias com granularidade parecida ou medir a resposta final (módulo 9).

**2. O cabeçalho de contexto funciona.** Entre as estratégias com 1 artigo por chunk, a mesma divisão por artigo vai de 39% para 52% no hit@1 (e de 0,598 para 0,642 no MRR) só com o cabeçalho. É o resultado mais limpo do experimento: mesmos chunks, mesma granularidade, só muda o texto embeddado.

**3. O semântico foi o pior.** Neste corpus, as fronteiras naturais já estão marcadas ("Art. N"), e o corte por similaridade ignorou essa estrutura. É coerente com estudos independentes (Chroma Research, 2024), que não encontraram vantagem consistente do chunking semântico.

**4. O parent-child não ganhou aqui.** Os artigos já são curtos (138 tokens em média), então "buscar pequeno, entregar grande" tem pouca margem, e o contexto entregue fica maior (1.480 tokens). Em documentos com seções longas (manuais, contratos), o resultado tende a ser outro.

**5. O tamanho da amostra limita as conclusões.** 33 perguntas: cada uma vale 3 pontos. Diferenças de até ~6 pontos (2 perguntas) não devem decidir nada. Para decisões reais, use centenas de perguntas (o módulo 9 mostra como gerar um golden set sintético).

## 4.5 Como escolher

```mermaid
flowchart TD
    A["Comece: recursivo<br/>~300 tokens, ~15% overlap"] --> B{"Documento tem<br/>estrutura clara?<br/>(títulos, artigos, funções)"}
    B -->|"sim"| C["Chunk por estrutura<br/>+ cabeçalho de contexto"]
    B -->|"não"| D["Fique no recursivo"]
    C & D --> E["Meça no golden set<br/>(hit@k, MRR, tokens)"]
    E --> F{"Falhas por chunk<br/>sem contexto?"}
    F -->|"sim"| G["Contextual Retrieval<br/>ou parent-child"]
    F -->|"não"| H{"Falhas por chunk<br/>com assuntos demais?"}
    H -->|"sim"| I["chunks menores<br/>ou proposições"]
    H -->|"não"| J["O gargalo não é o chunking:<br/>vá para o módulo 6"]
```

O princípio por trás do fluxo: **olhe as falhas**. Rode o golden set, abra as perguntas que erraram e veja o chunk que deveria ter vindo. Ele está partido sem contexto? Misturado com outro assunto? Ou existe inteiro, mas perde para outro por causa do vocabulário (aí o problema é de busca, não de chunking)?

## 4.6 Armadilhas comuns

- **Chunk maior que a janela do modelo de embedding**: o fim é truncado em silêncio (o lab 04 conta os truncados: zero em todas as estratégias).
- **Comparar estratégias com métrica enviesada pelo tamanho**, como discutido em 4.4.
- **Esquecer metadados no split**: depois de partir, ninguém mais sabe de que página, seção ou artigo veio o chunk. Calcule-os na hora do split (o lab 03 usa `add_start_index` para isso).
- **Overlap excessivo**: o top-5 vira 5 versões quase iguais do mesmo trecho.
- **Ajustar o chunking para 30 perguntas** e chamar de "otimizado". Isso é *overfitting* no golden set.
- **Tabelas e código partidos no meio**: trate-os como blocos indivisíveis ou com splitters próprios.

!!! lab "Na prática"
    O [lab 04](../labs.md#lab-04-chunking-lab) roda as sete estratégias com `uv run python run.py` (cerca de 2 minutos em CPU). Os desafios incluem implementar Contextual Retrieval com o Ollama e consertar a métrica para granularidades diferentes.

## Autoavaliação

??? question "1. Qual é a tensão central do chunking e qual a ideia geral das técnicas que a contornam?"
    Chunks pequenos dão vetores focados (busca precisa), mas perdem contexto; chunks grandes dão contexto, mas vetores "mornos" e mais tokens. As técnicas avançadas separam **o que é buscado** do **que é entregue ao LLM**: buscam numa representação pequena ou enriquecida (filho, cabeçalho, contexto gerado) e entregam um texto com sentido (pai, artigo inteiro).

??? question "2. O fixo-1200 teve hit@5 de 97%, o maior da tabela. Por que isso não o torna a melhor estratégia?"
    Porque cada chunk dele cobre em média 2,4 artigos, e a métrica conta acerto se qualquer artigo do chunk for o esperado. Chunks que cobrem mais artigos "acertam" mais por construção e entregam mais texto irrelevante ao LLM.

??? question "3. O que o cabeçalho de contexto faz e quanto custa?"
    Prefixa cada chunk com o caminho hierárquico (lei › capítulo › seção › artigo) e, nas continuações, com a frase de abertura do artigo, para que o embedding saiba do que o pedaço trata. Custa alguns tokens por chunk e nenhuma chamada de LLM. No lab 04, subiu o hit@1 da divisão por artigo de 39% para 52%.

??? question "4. Em que Contextual Retrieval difere do cabeçalho de contexto?"
    No cabeçalho, o contexto vem da estrutura do documento (títulos), de forma determinística. No Contextual Retrieval, um LLM lê o documento inteiro e escreve um contexto específico para cada chunk, e esse contexto vai também para o índice BM25. É mais geral (funciona sem estrutura explícita) e custa uma chamada de LLM por chunk.

??? question "5. Quando parent-child tende a ajudar e quando não?"
    Ajuda quando as unidades de sentido são longas (seções de manuais, cláusulas extensas): buscar em pedaços pequenos acha o trecho exato, e entregar a seção inteira dá contexto ao LLM. Ajuda pouco quando as unidades já são curtas, como os artigos do nosso corpus.

## Referências

- Anthropic (2024). [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval).
- Smith & Troynikov (2024). [Evaluating Chunking Strategies for Retrieval](https://research.trychroma.com/evaluating-chunking) (Chroma Research).
- Chen et al. (2023). [Dense X Retrieval: What Retrieval Granularity Should We Use?](https://arxiv.org/abs/2312.06648)
- Günther et al. (2024). [Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models](https://arxiv.org/abs/2409.04701).
- Greg Kamradt. [5 Levels of Text Splitting](https://github.com/FullStackRetrieval-com/RetrievalTutorials/blob/main/tutorials/LevelsOfTextSplitting/5_Levels_Of_Text_Splitting.ipynb).
- LangChain. [Text splitters](https://docs.langchain.com/oss/python/integrations/splitters).
- LlamaIndex. [Node parsers](https://developers.llamaindex.ai/python/framework/module_guides/loading/node_parsers/) (sentence window, hierárquico).
- Liu et al. (2023). [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172).
