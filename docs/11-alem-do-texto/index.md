# 11. Além do texto: grafos, imagens e tabelas

!!! abstract "Objetivos do módulo"
    - Reconhecer as perguntas que a busca por trechos não responde bem: globais, *multi-hop*, de agregação e sobre conteúdo visual.
    - Entender grafos de conhecimento e o GraphRAG da Microsoft, e quando o custo deles se paga.
    - Conhecer as abordagens de RAG multimodal (texto extraído, legendas, ColPali).
    - Usar Text-to-SQL quando a resposta está em dados estruturados, com as proteções necessárias.

---

## 11.1 Onde a busca por trechos falha

Todo RAG visto até aqui parte da mesma premissa: a resposta está em **poucos trechos parecidos com a pergunta**. Quatro tipos de pergunta quebram essa premissa:

| Tipo de pergunta | Exemplo no corpus | Por que trechos não bastam | Abordagem |
|---|---|---|---|
| **Global** | "Quais são os grandes temas da LGPD?" | a resposta é um resumo do corpus inteiro, não está em nenhum trecho | GraphRAG (resumos de comunidades) |
| **Multi-hop** | "Posso pedir a eliminação dos dados? Em que casos a empresa pode mantê-los?" | metade está no art. 18, a outra no art. 16, que o 18 cita | grafo de relações, agente (módulo 10) |
| **Agregação** | "Quantos artigos da LAI foram vetados?" | contar não é buscar: nenhum trecho diz "2" | Text-to-SQL |
| **Visual** | "O que mostra o fluxograma da página 12?" | não há texto para embeddar | RAG multimodal |

## 11.2 Grafos de conhecimento

Um **grafo de conhecimento** representa entidades como nós e relações como arestas, frequentemente na forma de **triplas** (origem, relação, destino): `(controlador) —deve comunicar→ (incidente de segurança)`. Ele guarda o que embeddings perdem: a **estrutura**. A similaridade de cosseno sabe que o art. 18 e o art. 16 falam de eliminação; o grafo sabe que o 18 **cita** o 16.

Há duas formas de construir um grafo:

| | Por regra (regex, parser, metadados) | Por LLM (extração de entidades e relações) |
|---|---|---|
| Custo | quase zero | uma ou mais chamadas de LLM por trecho |
| Precisão | alta, no que a regra cobre | variável: entidades duplicadas ("ANPD", "autoridade nacional"), relações inventadas |
| Cobertura | só o que é explícito e regular | relações semânticas implícitas |
| Exemplo | remissões entre artigos ("nos termos do art. 7º") | "(titular) —pode solicitar→ (eliminação)" |

Na prática, os dois se combinam: estrutura por regra onde ela existe (hierarquia de documentos, links, referências cruzadas, chaves de banco) e LLM para o resto. Os grafos costumam viver num banco de grafos (Neo4j, Amazon Neptune, ou o próprio Postgres com tabelas de arestas) e são consultados com linguagens como Cypher.

## 11.3 GraphRAG (Microsoft) e variantes

O **GraphRAG** ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)) ataca as perguntas **globais**. A indexação é cara e acontece uma vez:

```mermaid
flowchart LR
    D[documentos] --> C[chunks]
    C -->|LLM| E["entidades e<br/>relações (triplas)"]
    E --> G[grafo]
    G -->|"algoritmo de<br/>Leiden"| CM["comunidades<br/>(hierárquicas)"]
    CM -->|LLM| S["resumo de cada<br/>comunidade"]
```

Na consulta, há dois modos:

- **Busca global**: um *map-reduce* sobre os resumos de comunidade. Cada resumo gera uma resposta parcial, e as parciais são combinadas. Responde "quais os grandes temas?" melhor que o RAG por trechos, segundo o artigo, que mediu abrangência e diversidade das respostas.
- **Busca local**: parte das entidades citadas na pergunta e junta os vizinhos no grafo, os trechos de origem e os resumos relacionados.

O custo é o ponto fraco: uma chamada de LLM por trecho na indexação, mais os resumos. Por isso surgiram variantes mais baratas:

- **LazyGraphRAG** (Microsoft Research, 2024): adia o uso do LLM para a hora da consulta e usa extração barata (frases nominais) na indexação.
- **LightRAG** ([Guo et al., 2024](https://arxiv.org/abs/2410.05779)): grafo leve com recuperação em dois níveis (entidades específicas e temas) e atualização incremental.
- **HippoRAG** ([Gutiérrez et al., 2024](https://arxiv.org/abs/2405.14831)): grafo de frases nominais e *Personalized PageRank* a partir das entidades da pergunta, para *multi-hop*.

!!! tip "Quando um grafo vale o custo"
    Quando as perguntas exigem **seguir relações** (*multi-hop*) ou **resumir o corpus** (globais), e as relações não estão disponíveis de graça. Se as suas perguntas são locais ("qual o prazo de X?"), um RAG bem feito com reranking (módulo 6) ganha em custo e em qualidade. O experimento abaixo mostra as duas coisas no mesmo corpus.

## 11.4 O experimento do lab 10: o grafo que as leis já têm

Leis são um caso raro em que o grafo vem quase pronto: os artigos citam uns aos outros com uma sintaxe regular ("nos termos do inciso I do art. 7º desta Lei"). O lab 10 extrai essas remissões com regex, sem LLM, e acrescenta a hierarquia (lei › capítulo › seção › artigo), que faz o papel das "comunidades" do GraphRAG.

![Grafo de remissões da LGPD](../assets/img/m11-grafo-lgpd.png)

O grafo das três leis tem 160 artigos e **65 remissões** entre artigos da mesma lei, mais 5 remissões de uma lei do corpus a outra e 16 a normas fora do corpus (Constituição, outras leis). Os artigos mais citados são os "centrais" da LGPD, como esperado: o art. 7º (bases legais, citado por 4), o 18 (direitos do titular), o 6º (princípios) e o 46 (segurança).

Três achados que só aparecem olhando o grafo:

- **58% dos artigos não citam nem são citados.** O grafo é esparso: para a maioria das perguntas, ele não tem nada a acrescentar.
- **Um dos artigos mais citados não existe mais.** O art. 35 da LAI, citado por 3 artigos, foi **vetado**. Seguir a remissão leva a "(VETADO)". Um grafo extraído do texto herda as inconsistências do texto.
- **O grafo reproduz até erros da lei.** O art. 23, III da LGPD manda indicar um encarregado "nos termos do art. 39", mas o encarregado está no art. 41 (o 39 trata do operador). A aresta 23 → 39 está certa em relação ao texto e errada em relação à intenção.

### Expansão pelo grafo: ajuda onde deveria

O experimento compara, **com o mesmo número de trechos** enviados ao LLM:

- **denso**: os *k* chunks mais parecidos (lab 02);
- **denso + remissões**: os *k* − 2 (ou *k* − 3) mais parecidos, mais os chunks dos artigos **ligados por remissão** aos artigos desses chunks, escolhidos pela similaridade com a pergunta;
- **denso + mesma seção**: idem, com os artigos da mesma seção (a "comunidade").

Em dois conjuntos de perguntas: as 33 do golden set e 9 perguntas *multi-hop* (`datasets/golden/qa_multihop.jsonl`), cuja resposta completa exige dois artigos ligados por remissão. A métrica principal é **contexto completo**: a fração de perguntas em que **todos** os artigos esperados chegaram ao LLM.

| Conjunto | Trechos | denso | denso + remissões | denso + mesma seção |
|---|---|---|---|---|
| golden (33) | 5 | **87,9%** | 84,8% | 84,8% |
| golden (33) | 8 | **90,9%** | 87,9% | **90,9%** |
| multi-hop (9) | 5 | 44,4% | **66,7%** | 44,4% |
| multi-hop (9) | 8 | 66,7% | **88,9%** | 66,7% |

O grafo **ajuda muito onde a pergunta segue uma remissão** (+22 pontos nos dois orçamentos) e **atrapalha um pouco onde não segue** (−3 pontos no golden, que é quase todo de perguntas de um artigo): as vagas dadas aos vizinhos do grafo saem de trechos densos que às vezes eram os certos. A "mesma seção" não ajuda em nenhum dos dois.

!!! warning "As perguntas multi-hop são o melhor caso do grafo"
    As 9 perguntas foram escritas **a partir das arestas do grafo**: por construção, a segunda metade da resposta está num artigo citado pelo primeiro. Isso mostra que o mecanismo funciona, não a frequência com que esse tipo de pergunta aparece no seu uso real. Antes de adotar, meça no seu tráfego quantas perguntas são multi-hop. Uma saída intermediária é **rotear** (módulo 10): expandir pelo grafo só quando um classificador disser que a pergunta tem várias partes.

### Triplas por LLM: o que o regex não vê

O regex encontra remissões explícitas, mas não encontra relações como "o controlador deve comunicar o incidente à ANPD". `run.py triples` pede ao `gemma3:4b` triplas (sujeito, relação, objeto) de 4 artigos, com saída estruturada. Alguns exemplos reais:

| Artigo | Boas | Ruins |
|---|---|---|
| LGPD art. 48 (incidente) | (Controlador) —deve comunicar→ (Autoridade Nacional); (Comunicação) —deve mencionar→ (Titulares Envolvidos) | — |
| LAI art. 11 (acesso) | (Órgão Público) —deve indicar→ (Razões da Recusa); (Requerente) —deve ser informado→ (Possibilidade de Recurso) | — |
| LGPD art. 18 (direitos) | (Titular) —pode→ (peticionar) | (Controlador) —deve→ (fornecer); (Agente de Tratamento) —deve→ (realizar); a mesma tripla (Titular) —tem→ (direito) duas vezes |
| Marco Civil art. 19 | (Provedor) —pode→ (ser responsabilizado) | (Ordem Judicial) —deve→ (contener); (Juiz) —pode→ (antecipar) |

Nos artigos com estrutura narrativa (LGPD 48, LAI 11), as triplas são boas. No art. 18, uma lista de nove incisos, o modelo **perdeu o objeto**: "deve fornecer" o quê? Uma tripla assim não serve para busca nem para navegação. E **nenhuma tripla reproduz as remissões** que o regex achou (o art. 18 cita os arts. 8º, 9º, 14 e 16): as duas extrações são complementares.

Para um grafo de verdade, o que faltaria é exatamente o que torna o GraphRAG caro: um **vocabulário fechado** de entidades e relações (no lugar de texto livre), **resolução de entidades** ("ANPD", "autoridade nacional" e "Autoridade Nacional de Proteção de Dados" são o mesmo nó) e **revisão** por amostragem. Com um modelo de 4B, sem essas três coisas, o grafo extraído por LLM tem mais ruído que o grafo de regex.

## 11.5 RAG multimodal

Documentos reais têm figuras, tabelas, fluxogramas, PDFs escaneados e slides. O texto extraído de um PDF (módulo 3) perde tudo que é visual. As abordagens, da mais simples à mais nova:

| Abordagem | Como funciona | Prós | Contras |
|---|---|---|---|
| **Texto extraído + OCR** | parser de PDF; OCR (Tesseract, Docling) para páginas escaneadas | simples, usa o RAG que você já tem | perde gráficos e layout; tabelas viram texto bagunçado |
| **Legendas por modelo de visão** | um VLM descreve cada figura e tabela; a descrição é indexada como texto | busca por texto encontra imagens | custo de uma chamada por figura; a descrição pode omitir o detalhe que a pergunta pede |
| **Embeddings multimodais** | modelos como CLIP põem texto e imagem no mesmo espaço vetorial | busca "texto → imagem" direta | bons para fotos, fracos para documentos densos |
| **ColPali** ([Faysse et al., 2024](https://arxiv.org/abs/2407.01449)) | embedda a **imagem da página** inteira, com vários vetores por página (interação tardia, como o ColBERT); sem OCR | lida com tabelas, gráficos e layout; pipeline de ingestão mínimo | índice maior (vários vetores por página); o gerador precisa ser um modelo de visão |

Na geração, o padrão é mandar ao modelo de visão **a imagem da página recuperada** junto com a pergunta. O `gemma3:4b` usado no material aceita imagens (capacidade `vision` no Ollama), assim como os modelos Claude.

**Tabelas** merecem cuidado especial: serialize em Markdown ou HTML (preserva linhas e colunas), mantenha a tabela inteira num chunk (ou repita o cabeçalho em cada pedaço) e considere indexar também um resumo em linguagem natural da tabela.

## 11.6 Text-to-SQL: quando a resposta é uma conta

"Quantos artigos tem cada lei?" não tem resposta em nenhum trecho, mas é uma consulta trivial numa tabela. **Text-to-SQL** é um RAG em que o "documento recuperado" é o **esquema** do banco e a "geração" é uma consulta SQL, executada pelo seu código:

```mermaid
flowchart LR
    Q[pergunta] --> P["prompt:<br/>esquema + pergunta"]
    P -->|LLM| S[SQL]
    S --> V{"validação:<br/>só SELECT?"}
    V -- sim --> DB[("banco<br/>somente leitura")]
    DB --> R[linhas]
    R -->|"LLM (opcional)"| A[resposta em texto]
```

O lab 10 monta uma tabela SQLite com os metadados dos 160 artigos (lei, capítulo, seção, se foi vetado, tamanho, quantas vezes é citado) e pede ao `gemma3:4b` o SQL de quatro perguntas:

| Pergunta | SQL gerado | Resultado | Avaliação |
|---|---|---|---|
| Quantos artigos tem cada lei? | `SELECT lei, COUNT(*) AS total FROM artigos GROUP BY lei` | LAI 49, LGPD 79, Marco Civil 32 | ✅ |
| Quais artigos da LAI foram vetados? | `SELECT artigo FROM artigos WHERE lei = 'LAI' AND vetado = 1` | 19 e 35 | ✅ |
| Qual capítulo da LGPD tem mais artigos, e quantos? | `SELECT capitulo FROM artigos WHERE lei = 'LGPD' GROUP BY capitulo ORDER BY COUNT(*) DESC LIMIT 1` | Capítulo IX (ANPD e CNPD) | ⚠️ capítulo certo, mas sem o "quantos" (19): faltou `COUNT(*)` no `SELECT` |
| Quais são os 3 artigos mais citados? | `SELECT lei, artigo FROM artigos ORDER BY citado_por DESC LIMIT 3` | LGPD 7, LAI 24, LAI 35 | ⚠️ o 1º está certo (4 citações), mas **sete** artigos empatam com 3: o `LIMIT 3` escolheu dois deles arbitrariamente |

As quatro consultas são válidas e executam. O tipo de erro é o que importa: **SQL que roda e devolve uma resposta plausível, mas incompleta**. Nenhuma mensagem de erro avisa que faltou a contagem ou que havia empate. (Detalhe curioso: o LAI art. 35 está entre os "mais citados" e foi **vetado**: as remissões continuam no texto da lei, apontando para um artigo que não existe mais.)

Na quarta pergunta, o problema está na própria pergunta: "os 3 mais citados" não tem resposta única. Um sistema de Text-to-SQL melhor mostra as linhas e o SQL ao usuário, para que ele perceba o empate, ou usa `RANK()` em vez de `LIMIT`.

Proteções que não são opcionais:

- **Usuário de banco somente leitura** (no lab, `mode=ro` do SQLite), nunca as credenciais da aplicação. A validação "só SELECT" é uma segunda barreira, não a primeira.
- **Esquema descrito no prompt com comentários** sobre o significado de cada coluna e os valores possíveis. A maior parte dos erros vem de o modelo não saber que a coluna `lei` guarda "LGPD", e não "lgpd".
- **Limites**: `LIMIT` nas consultas, tempo máximo de execução, e nada de tabelas com dados que o usuário não pode ver (o LLM vai consultar o que estiver no esquema).
- **Avaliação com gabarito**: compare o **resultado** da consulta com o esperado, não o texto do SQL (duas consultas diferentes podem estar certas). Os benchmarks da área, como o [Spider](https://yale-lily.github.io/spider) e o [BIRD](https://bird-bench.github.io/), medem assim.

Num sistema real, Text-to-SQL é mais uma **ferramenta** do agente (módulo 10): o roteador decide se a pergunta é sobre o texto das leis (busca) ou sobre contagens e listas (SQL).

## 11.7 Armadilhas comuns

- **GraphRAG para perguntas locais.** Se as perguntas são "qual o prazo de X?", o grafo custa caro e pode até piorar (lab 10, golden set).
- **Grafo sem curadoria.** Entidades duplicadas, arestas para artigos vetados, relações inventadas pelo LLM: o grafo precisa de validação como qualquer índice.
- **Descrição de imagem como verdade.** A legenda gerada por um VLM é uma interpretação; para perguntas sobre detalhes (valores num gráfico), mande a imagem ao gerador.
- **SQL gerado com permissão de escrita.** Um `DROP TABLE` gerado por engano, ou induzido por *prompt injection*, é um incidente.
- **Esquema enorme no prompt.** Com centenas de tabelas, recupere primeiro as tabelas relevantes (RAG sobre o esquema) e só então gere o SQL.

!!! lab "Na prática"
    O [lab 10](../labs.md#lab-10-graphrag) extrai o grafo de remissões, gera a figura, mede a expansão pelo grafo nos dois conjuntos de perguntas, extrai triplas com LLM e roda o Text-to-SQL.

## Autoavaliação

??? question "1. Que tipo de pergunta o GraphRAG da Microsoft foi feito para responder?"
    Perguntas globais, de resumo do corpus inteiro ("quais os grandes temas?"), que o RAG por trechos não responde porque a resposta não está em nenhum trecho. Ele usa resumos de comunidades do grafo e um *map-reduce* na consulta.

??? question "2. No lab 10, por que a expansão pelo grafo piora um pouco o golden set e melhora muito as perguntas multi-hop?"
    Com orçamento fixo de trechos, cada vizinho do grafo ocupa a vaga de um trecho denso. Nas perguntas de um artigo, essas vagas às vezes eram dos trechos certos; nas multi-hop, o vizinho do grafo é justamente a metade que faltava.

??? question "3. Cite uma vantagem e uma desvantagem de construir o grafo com LLM em vez de regras."
    Vantagem: captura relações semânticas implícitas, que não têm sintaxe regular. Desvantagem: custo (chamadas por trecho) e qualidade variável (duplicatas, relações inventadas).

??? question "4. Como o ColPali dispensa o OCR?"
    Ele embedda a imagem da página inteira, com vários vetores por página (interação tardia), usando um modelo de visão. A busca compara a pergunta com esses vetores, sem extrair texto.

??? question "5. Quais as duas proteções mínimas de um Text-to-SQL?"
    Conexão com usuário somente leitura e validação de que o SQL é uma consulta (SELECT), além de limites de linhas e tempo. Avalie pelo resultado da consulta, não pelo texto do SQL.

## Referências

- Edge et al. [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130) (Microsoft GraphRAG, 2024). Projeto: [microsoft.github.io/graphrag](https://microsoft.github.io/graphrag/).
- Guo et al. [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779) (2024).
- Gutiérrez et al. [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831) (2024).
- Faysse et al. [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449) (2024).
- Neo4j. [GraphRAG — documentação](https://neo4j.com/labs/genai-ecosystem/graphrag/).
- Spider ([yale-lily.github.io/spider](https://yale-lily.github.io/spider)) e BIRD ([bird-bench.github.io](https://bird-bench.github.io/)): benchmarks de Text-to-SQL.
- NetworkX. [Documentação](https://networkx.org/documentation/stable/).
