# 9. Avaliação: medir para melhorar

!!! abstract "Objetivos do módulo"
    - Separar a avaliação da recuperação da avaliação da geração, e saber o que cada métrica mede.
    - Construir e manter um golden set útil.
    - Usar LLM-as-judge com critério, inclusive **avaliando o avaliador**.
    - Transformar a avaliação num portão de regressão, como testes automatizados.

---

## 9.1 Por que "testar algumas perguntas" não basta

Todo RAG passa por uma fase de *vibe check*: o time faz dez perguntas, as respostas parecem boas, o sistema vai para produção. O problema aparece na primeira mudança: um prompt novo, outro modelo, outro chunking. Você melhorou ou piorou? Nas dez perguntas que você lembra, talvez melhorou; nas outras mil, ninguém sabe.

Para um dev, a analogia é direta: **avaliação é a suíte de testes do RAG**. Ela tem testes unitários (métricas de recuperação, baratas e determinísticas), testes de integração (qualidade da resposta, mais caros) e um portão no CI que impede regressões. A diferença é que os resultados são estatísticos: uma mudança pode melhorar 5 perguntas e piorar 2.

Os labs deste material já fizeram isso desde o lab 02: toda técnica nova foi comparada com a linha de base no mesmo golden set. Este módulo organiza a prática.

## 9.2 O que avaliar: as três peças

```mermaid
flowchart LR
    Q["pergunta"] --> R["recuperação"] --> C["contexto"] --> G["geração"] --> A["resposta"]
    Q -.->|"relevância do contexto<br/>(o contexto serve à pergunta?)"| C
    C -.->|"fidelidade / groundedness<br/>(a resposta vem do contexto?)"| A
    Q -.->|"relevância da resposta<br/>(responde ao que foi perguntado?)"| A
```

Essa é a "tríade do RAG" popularizada pelo TruLens. Com um golden set, ganha-se uma quarta medida: a **correção** da resposta contra uma referência. Cada falha tem um culpado diferente:

| Sintoma | Métrica que denuncia | Onde mexer |
|---|---|---|
| Resposta errada, contexto sem a informação | recall/hit da recuperação | chunking, embeddings, híbrida, reranking (módulos 4–6) |
| Resposta errada, contexto **com** a informação | correção baixa com fidelidade alta ou baixa | prompt, modelo de geração, menos ruído no contexto (módulo 7) |
| Resposta com fatos que não estão no contexto | fidelidade | prompt (regra de recusa), modelo |
| Resposta correta, mas sobre outra coisa | relevância da resposta | prompt, reescrita da pergunta (módulo 8) |

## 9.3 Métricas de recuperação

Barata, determinística, sem LLM. Rode a cada mudança.

| Métrica | Pergunta que responde | Fórmula (por pergunta, média no conjunto) |
|---|---|---|
| **Hit rate@k** | algum relevante veio no top-k? | 1 se sim, 0 se não |
| **Recall@k** | que fração dos relevantes veio? | relevantes no top-k ÷ total de relevantes |
| **Precisão@k** | que fração do top-k é relevante? (ruído enviado ao LLM) | relevantes no top-k ÷ k |
| **MRR@k** | quão alto veio o primeiro relevante? | 1 ÷ posição do primeiro relevante |
| **nDCG@k** | quão bem ordenados estão **todos** os relevantes? | DCG ÷ DCG ideal, com DCG = Σ rel_i ÷ log₂(i + 1) |

Como escolher: **hit rate** e **MRR** quando basta um trecho para responder (nosso caso: um artigo); **recall** e **nDCG** quando a resposta precisa de vários trechos (comparações, listas, *multi-hop*); **precisão** para enxergar o ruído que o LLM recebe.

No RAG do lab 02 (k = 5), o lab 07 mede:

| hit rate@5 | MRR@5 | precisão@5 | nDCG@5 |
|---|---|---|---|
| 0,939 | 0,689 | **0,273** | 0,517 |

As duas primeiras já eram conhecidas. A precisão@5 é a novidade: só 27% dos trechos enviados ao LLM contêm o artigo esperado. O nDCG@5 de 0,52 diz a mesma coisa por outro ângulo: há mais trechos relevantes no índice (artigos partidos em vários chunks) do que os que aparecem no topo.

## 9.4 O golden set

O golden set é o ativo mais valioso da avaliação, e o mais trabalhoso. O nosso (`datasets/golden/qa.jsonl`) tem 37 perguntas escritas à mão e conferidas contra o texto das leis: 33 com resposta no corpus e 4 fora dele. Cada item tem a pergunta, os artigos esperados e uma resposta de referência.

**De onde tirar perguntas:**

1. **Logs reais** de usuários (o melhor, depois que o sistema existe), anonimizados.
2. **Especialistas do domínio**: peça 20 perguntas a quem atende os usuários hoje.
3. **Geração sintética**: um LLM lê cada chunk e escreve perguntas que ele responde (RAGAS, LlamaIndex e DeepEval têm geradores prontos). É rápido, mas as perguntas tendem a copiar o vocabulário do trecho, o que favorece a busca. **Revise** uma amostra e reescreva em linguagem de usuário.

**O que cobrir:**

- tipos de pergunta reais: em linguagem de leigo, com termos técnicos, com números e códigos (o conjunto lexical do lab 06), comparativas, de acompanhamento;
- **perguntas sem resposta no corpus**, para medir a recusa — inclusive as "pegadinhas", que parecem estar no corpus e não estão (o nosso tem "pena de prisão por invasão de computador" e "o que diz o GDPR");
- os casos que já falharam em produção (todo bug vira um caso de teste).

**Tamanho:** dezenas de perguntas pegam regressões grandes; para comparar técnicas com diferenças de poucos pontos, são precisas centenas. Com 33 perguntas, cada uma vale 3 pontos percentuais (veja os avisos nos módulos 4 e 6).

**Manutenção:** versione o golden set junto com o código; quando o corpus muda (lei alterada, documento novo), revise as referências.

## 9.5 Checagens determinísticas da resposta

Antes de chamar um LLM para julgar, extraia tudo o que o código consegue verificar sozinho:

- **Recusa**: nas perguntas fora do corpus, a resposta diz que não encontrou? Nas perguntas com resposta, ela recusa indevidamente?
- **Citações**: há citação? Os ids existem? O trecho citado contém o artigo esperado (*precisão das citações*)?
- **Formato e tamanho**: JSON válido, idioma, limite de caracteres, resposta cortada por limite de tokens.
- **Conteúdo proibido**: dados pessoais, termos vetados, links externos.

São baratas, reprodutíveis e não têm o viés de um juiz. A regex de recusa do lab 07 é imperfeita (o modelo pode recusar com palavras que ela não prevê); um campo booleano na saída estruturada (módulo 7) resolve.

## 9.6 LLM-as-judge

Para o que o código não verifica (a resposta está correta? cada afirmação está no contexto?), usa-se um LLM como avaliador. Zheng et al. (2023) mostraram que juízes fortes concordam com humanos em proporção parecida à concordância entre dois humanos, mas também documentaram vieses:

| Viés | O que é | Mitigação |
|---|---|---|
| **Posição** | em comparações A × B, prefere a primeira (ou a segunda) | avaliar nas duas ordens |
| **Verbosidade** | prefere respostas mais longas | critérios explícitos; nota por fatos, não por estilo |
| **Autopreferência** | prefere respostas do próprio modelo | juiz de outra família; ou ao menos saber que o viés existe |
| **Leniência** | dá nota alta para tudo | escala curta e definida; exemplos de nota baixa |

Boas práticas, todas aplicadas no lab 07:

1. **Escala curta e ancorada** (0 = incorreta, 1 = parcial, 2 = correta, com a definição de cada uma) em vez de "de 1 a 10".
2. **Justificativa antes da nota**: o modelo raciocina e depois decide.
3. **Saída estruturada** (JSON com schema) para não precisar interpretar texto livre.
4. **Uma métrica por chamada**, com prompt específico.
5. **Temperatura 0 e cache**: reprodutível e barato de rodar de novo.
6. **Avaliar o avaliador**: montar pares com nota conhecida e medir se o juiz acerta.

### Avaliando o avaliador

O lab 07 cria três tipos de caso a partir das respostas de referência: a própria referência (deve tirar 2), a referência com **um número trocado** ("15 dias" → "31 dias", deve tirar 0) e a referência de **outra pergunta** (deve tirar 0). O segundo tipo é o mais difícil e o mais importante: é exatamente o erro que um RAG comete (o prazo do artigo vizinho).

Resultado com o `gemma3:4b` como juiz (24 casos):

| Caso | Nota esperada | Acertos do juiz |
|---|---|---|
| a própria referência | 2 | 8 de 8 (100%) |
| referência com um número de conteúdo trocado | 0 | 7 de 8 (88%) |
| referência de outra pergunta | 0 | 8 de 8 (100%) |

O único erro: trocar "ultrassecreta: 25 anos" por "51 anos" numa lista de três prazos passou como correta.

!!! warning "A primeira versão deste teste estava errada"
    Na primeira rodada, o juiz acertou só **30%** dos "números trocados". Antes de concluir que o juiz era ruim, olhamos os casos: a função de corrupção trocava o **primeiro número** do texto, que em 9 de 10 referências era o número do artigo citado no fim ("(LGPD, art. 18)" → "(LGPD, art. 37)"). O "erro" plantado era uma citação diferente, não um fato errado, e o juiz, com razão, o ignorava. Corrigida a corrupção para trocar só prazos, valores e percentuais, o acerto foi para 88%. A lição vale para toda meta-avaliação: **leia os casos de teste**, porque um teste mal construído mede o teste, não o juiz.

### Fidelidade (*faithfulness*)

A fidelidade não precisa de referência: verifica se cada afirmação da resposta aparece no contexto. Por isso pode rodar **em produção**, sobre o tráfego real, para detectar alucinações. A receita do RAGAS, que o lab 07 segue: (1) o LLM quebra a resposta em afirmações atômicas; (2) para cada uma, decide se o contexto a sustenta; (3) fidelidade = sustentadas ÷ total.

## 9.7 Resultados do lab 07

RAG do lab 02 (`gemma3:4b`, k = 5) avaliado pelo próprio `gemma3:4b` como juiz, em CPU: ~36 s por resposta e mais ~1 h de juiz para as 37 perguntas. O portão de regressão (`run.py gate`) passou em todos os limites de `thresholds.json`.

**Métricas determinísticas** (sem LLM, reprodutíveis):

| Métrica | Valor |
|---|---|
| recusa correta (4 perguntas fora do corpus) | **100%** |
| "recusa" indevida (33 perguntas com resposta) | 6% (2) |
| respostas com pelo menos uma citação `[n]` | 79% |
| precisão das citações (citou um trecho relevante) | 62% |

As duas "recusas indevidas" não são recusas: o modelo escreve "Não encontrou a informação nos documentos." e, na linha seguinte, **responde**, com o artigo certo entre as fontes. O detector por regex conta isso como recusa. É um defeito da geração (o prompt pede para recusar *ou* responder, e o modelo pequeno faz os dois) que só aparece lendo os casos.

**Juiz de correção** (resposta × referência, nota 0–2):

| Nota 2 (correta) | Nota 1 (parcial) | Nota 0 (incorreta) | Média |
|---|---|---|---|
| 70% (23) | 18% (6) | 12% (4) | 1,58 |

As quatro notas 0 são erros reais. Por exemplo, em "a LGPD se aplica a dados usados em reportagens?" o RAG respondeu "Sim", e o art. 4º diz o contrário. O juiz também falhou uma vez: entrou em laço repetindo texto, e o Ollama abortou ("token repeat limit"). O lab conta essas falhas no relatório (`falhas_do_juiz`) em vez de derrubar a avaliação.

**Juiz de fidelidade: 0,99, e esse número não vale nada.** O juiz aprovou 158 de 159 afirmações, inclusive a afirmação "a LGPD se aplica a dados utilizados em reportagens jornalísticas", tirada de um contexto que contém o art. 4º ("Esta Lei **não** se aplica ao tratamento de dados pessoais [...] realizado para fins exclusivamente jornalísticos"). Um modelo de 4B, diante de uma afirmação que reusa as palavras do contexto, diz "sustentada". Repare que o juiz de **correção** pegou o mesmo erro: comparar com uma referência curta é uma tarefa mais fácil do que verificar afirmação por afirmação contra 5 trechos de lei.

!!! danger "Lição: métrica sem meta-avaliação é decoração"
    O lab meta-avaliou o juiz de correção (88–100%) e não o de fidelidade, e só o primeiro se mostrou confiável. Antes de usar uma fidelidade de 0,99 para tomar uma decisão, plante afirmações falsas e confira se o juiz as derruba. Na prática: use um juiz bem mais forte que o gerador (Claude, GPT-4-class, ou um modelo local de 27B+) para a fidelidade, e mantenha a meta-avaliação no CI junto com o portão.

## 9.8 Ferramentas

| Ferramenta | O que oferece |
|---|---|
| [RAGAS](https://docs.ragas.io/) | métricas de RAG prontas (fidelidade, relevância, precisão e recall de contexto, correção), geração de golden set sintético |
| [DeepEval](https://deepeval.com/) | métricas como testes no estilo pytest, inclusive para RAG e agentes |
| [TruLens](https://www.trulens.org/) | a tríade do RAG, com rastreamento |
| [LangSmith](https://docs.langchain.com/langsmith/evaluation) | datasets, experimentos e comparação entre versões, integrado ao LangChain |
| [Langfuse](https://langfuse.com/docs/evaluation/overview), [Arize Phoenix](https://arize.com/docs/phoenix) | observabilidade open source com avaliação; *traces* de produção viram datasets |

Um exemplo com o RAGAS e um juiz local via Ollama (a API do RAGAS muda bastante entre versões; este código foi conferido com a 0.4):

```python
from langchain_ollama import ChatOllama
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import ContextRecall, Faithfulness, LLMContextPrecisionWithReference

judge = LangchainLLMWrapper(ChatOllama(model="gemma3:4b", num_ctx=8192, temperature=0))
dataset = EvaluationDataset.from_list([
    {"user_input": pergunta, "retrieved_contexts": [c.text for c in chunks],
     "response": resposta, "reference": referencia}
    for pergunta, chunks, resposta, referencia in exemplos
])
result = evaluate(dataset, metrics=[Faithfulness(), ContextRecall(), LLMContextPrecisionWithReference()], llm=judge)
print(result.to_pandas())
```

O lab 07 implementa as métricas na mão, em vez de usar o RAGAS, por dois motivos didáticos: os prompts do juiz ficam visíveis (e em português), e dá para avaliar o avaliador. Em projetos reais, as ferramentas poupam trabalho, mas **os mesmos cuidados valem**: leia os prompts que elas usam e valide o juiz no seu domínio.

## 9.9 Avaliação contínua: o portão de regressão

```mermaid
flowchart LR
    PR["mudança<br/>(prompt, modelo,<br/>chunking, índice)"] --> E["avaliação<br/>no golden set"]
    E --> G{"métricas acima<br/>dos limites?"}
    G -->|"sim"| M["merge / deploy"]
    G -->|"não"| X["bloqueia e<br/>mostra o que caiu"]
    P["produção"] -->|"amostra do tráfego<br/>+ feedback 👍👎"| D["novos casos<br/>no golden set"] --> E
```

O `gate` do lab 07 lê limites mínimos de um JSON e sai com código 1 se alguma métrica cair abaixo. Rode as métricas determinísticas a cada *commit* e as com LLM antes de cada release (ou à noite), porque custam tempo e dinheiro.

Em produção, complete o ciclo: monitore a fidelidade numa amostra do tráfego, colete o feedback dos usuários e transforme as respostas ruins em novos itens do golden set.

## 9.10 Armadilhas comuns

- **Golden set que só tem um tipo de pergunta**: esconde ganhos e perdas (módulo 6).
- **Perguntas sintéticas que copiam o texto do chunk**: inflam as métricas de recuperação.
- **Confiar no juiz sem validá-lo**, especialmente um modelo pequeno.
- **Usar o mesmo modelo para gerar e julgar** sem saber do viés de autopreferência.
- **Comparar números de execuções com configurações diferentes** (outro k, outro chunking, outro golden set).
- **Otimizar para a métrica**: ajustar o prompt até o juiz gostar, sem ler as respostas.
- **Avaliar só a resposta final**: quando cai, não se sabe se foi a busca ou a geração. Meça as peças separadamente.

!!! lab "Na prática"
    O [lab 07](../labs.md#lab-07-avaliacao) faz tudo isso com `uv run python run.py all`.

## Autoavaliação

??? question "1. A correção caiu, mas o hit rate e o MRR continuam iguais. Onde está o problema?"
    Na geração: o contexto continua trazendo o trecho certo, mas a resposta piorou. Olhe o prompt, o modelo de geração, a quantidade de ruído no contexto e a fidelidade.

??? question "2. Quando usar nDCG em vez de MRR?"
    Quando a resposta depende de vários trechos relevantes e importa a ordem de todos eles. O MRR só considera o primeiro relevante.

??? question "3. Por que incluir perguntas sem resposta no corpus no golden set?"
    Para medir se o sistema admite que não sabe. Sem elas, um sistema que sempre responde algo (e alucina quando não há informação) parece ótimo nas métricas.

??? question "4. Como validar um LLM-as-judge?"
    Com casos de nota conhecida: respostas corretas (a própria referência), respostas sutilmente erradas (um número trocado) e respostas de outra pergunta. Se o juiz não separa esses casos, suas notas nas respostas reais não significam muito. O ideal é complementar com uma amostra rotulada por humanos.

??? question "5. Quais métricas você colocaria no portão de CI a cada commit, e quais só antes de releases?"
    A cada commit: as determinísticas e baratas (hit rate, MRR, precisão das citações, recusa nas perguntas fora do corpus). Antes de releases: as que usam LLM (correção e fidelidade com juiz), por custo e tempo.

## Referências

- Es et al. (2023). [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217).
- Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685).
- Saad-Falcon et al. (2023). [ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems](https://arxiv.org/abs/2311.09476).
- Järvelin & Kekäläinen (2002). [Cumulated gain-based evaluation of IR techniques](https://dl.acm.org/doi/10.1145/582415.582418) — a origem do nDCG.
- Hamel Husain. [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) e [Creating a LLM-as-a-Judge That Drives Business Results](https://hamel.dev/blog/posts/llm-judge/).
- Anthropic. [Define success criteria and build evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests).
