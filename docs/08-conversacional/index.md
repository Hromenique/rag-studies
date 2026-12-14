# 8. RAG conversacional: histórico, memória e streaming

!!! abstract "Objetivos do módulo"
    - Entender por que um chatbot RAG não é "um RAG chamado várias vezes".
    - Dominar a reescrita da pergunta (*query condensation*) e as estratégias de memória.
    - Saber quando usar uma cadeia LCEL e quando usar um grafo (LangGraph).
    - Entregar a resposta em streaming, com fontes, por uma API HTTP.

---

## 8.1 O problema das perguntas de acompanhamento

Numa conversa, a segunda pergunta raramente faz sentido sozinha:

> **Usuário:** Posso pedir para uma empresa apagar meus dados?
> **Assistente:** Sim. O art. 18 da LGPD garante ao titular a eliminação dos dados tratados com consentimento [1]…
> **Usuário:** **E em quanto tempo ela precisa responder?**

Se a busca usar a última mensagem literal, o embedding de "E em quanto tempo ela precisa responder?" não tem nada de LGPD, eliminação ou titular. A busca volta com prazos de qualquer coisa: recurso na LAI, guarda de registros no Marco Civil. O LLM, que vê o histórico, até entende a pergunta, mas recebe os documentos errados.

## 8.2 Reescrita da pergunta (*condense question*)

A solução clássica é um passo de LLM **antes** da busca: dado o histórico e a nova mensagem, escrever uma pergunta autônoma.

```mermaid
flowchart LR
    H["histórico +<br/>'E em quanto tempo<br/>ela precisa responder?'"] --> C["LLM: reescreva como<br/>pergunta autônoma"]
    C --> Q["'Em quanto tempo a empresa<br/>deve atender ao pedido de<br/>eliminação dos dados?'"]
    Q --> R["busca"] --> G["LLM: responde com<br/>documentos + histórico"]
```

O prompt do lab 08:

```text
Dado o histórico de uma conversa e uma nova mensagem do usuário, reescreva a nova mensagem como
uma pergunta autônoma, que possa ser entendida sem o histórico (substitua "isso", "ela",
"e quanto a…" pelo assunto a que se referem). Se a mensagem já for autônoma, repita-a sem
mudanças. Responda só com a pergunta.
```

Custos e cuidados:

- **Uma chamada de LLM a mais por turno** (latência). Pule a reescrita no primeiro turno, como faz o lab 08, e considere um modelo menor só para essa tarefa.
- **A reescrita pode errar** e "inventar" um assunto. Mostre ao usuário a pergunta usada na busca (a interface do lab 08 mostra "Busca: …") e registre-a nos logs: é o primeiro lugar a olhar quando uma resposta de acompanhamento sai errada.
- **Mudança de assunto**: "Agora, sobre a LAI…" não deve herdar o contexto da LGPD. O "repita sem mudanças" do prompt cuida do caso comum.

Alternativas: buscar com a concatenação das últimas mensagens (barato, mas dilui o embedding) ou deixar o LLM decidir se e o que buscar, chamando uma ferramenta de busca (RAG agêntico, módulo 10).

## 8.3 Memória: o que guardar e o que mandar ao modelo

São duas perguntas diferentes:

| | Onde fica | Exemplos |
|---|---|---|
| **Persistência** (o que o servidor guarda) | banco, por id de conversa | checkpointer do LangGraph (memória, SQLite, Postgres, Redis); tabela de mensagens |
| **Janela** (o que vai em cada chamada) | o prompt | últimas N trocas; resumo das antigas + últimas N; mensagens relevantes recuperadas por similaridade |

Estratégias de janela, da mais simples para a mais elaborada:

1. **Últimas N trocas** (o lab 08 usa N = 3). Previsível e barato; esquece o começo de conversas longas.
2. **Resumo móvel**: quando o histórico passa de um limite, um LLM resume as trocas antigas num parágrafo que fica no prompt.
3. **Memória recuperável**: as mensagens antigas viram documentos num índice, e as relevantes são buscadas como no RAG. É a base da "memória de longo prazo" entre sessões.

!!! warning "Os documentos recuperados não precisam ir para o histórico"
    Guarde no histórico a pergunta e a resposta, não o contexto de 2 mil tokens que gerou a resposta. Caso contrário, cada turno carrega os documentos de todos os turnos anteriores, e a janela estoura em poucas trocas. Se precisar do contexto antigo (para auditoria ou para responder "de onde veio isso?"), guarde-o à parte, no estado do grafo, como faz o lab 08 com `docs`.

## 8.4 Cadeia (LCEL) ou grafo (LangGraph)?

O lab 03 montou o RAG como uma **cadeia** LCEL: `retriever | prompt | llm | parser`. Uma cadeia é um pipeline linear e sem estado. Um chatbot precisa de:

- **estado** que persiste entre chamadas (mensagens, última pergunta reescrita, documentos);
- **desvios** ("se for só 'obrigado', não busque"; "se a busca não achou nada relevante, reformule e tente de novo");
- **retomada** (o processo reinicia e a conversa continua).

O **LangGraph** modela isso como um grafo de estados: nós são funções que recebem o estado e devolvem uma atualização; arestas (fixas ou condicionais) dizem qual nó roda depois; um *checkpointer* salva o estado a cada passo, por `thread_id`.

```python
class ChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]   # o redutor add_messages ACRESCENTA
    question: str
    docs: list[Document]

graph = StateGraph(ChatState)
graph.add_node("condense", condense)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_edge(START, "condense")
graph.add_edge("condense", "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)
app = graph.compile(checkpointer=InMemorySaver())

app.invoke({"messages": [("user", "E em quanto tempo?")]},
           {"configurable": {"thread_id": "conversa-42"}})
```

Para um dev Java, a analogia é uma **máquina de estados** (como o Spring Statemachine) com persistência por id: cada nó é um handler, o estado é um objeto imutável atualizado por *reducers* (como no Redux), e o checkpointer é o repositório.

!!! tip "Regra prática"
    Fluxo linear, sem estado entre chamadas: **LCEL** (ou código Python simples). Conversa, laços, desvios condicionais, humano no meio do fluxo ou retomada: **LangGraph**. O módulo 10 usa os desvios para construir RAG agêntico.

## 8.5 Streaming

Um modelo local em CPU leva dezenas de segundos para terminar uma resposta; um modelo de ponta via API, alguns segundos. Em qualquer caso, **mostrar os tokens conforme chegam** muda a percepção de velocidade: o usuário começa a ler em 1 a 2 segundos.

O desenho do lab 08 envia, por **Server-Sent Events** (SSE), uma sequência de eventos:

```text
event: question   → a pergunta reescrita, para transparência
event: sources    → as fontes numeradas, antes da resposta (o usuário já vê de onde ela virá)
event: token      → pedaços da resposta
event: token      → ...
event: done
```

O LangGraph entrega os dois tipos de informação ao mesmo tempo com `stream_mode=["updates", "messages"]`: `updates` traz o que cada nó devolveu (pergunta, documentos), e `messages` traz os tokens do LLM conforme ele gera, com o nome do nó de origem. Um detalhe que pegou o lab: o modo `messages` emite também a mensagem final completa que o nó grava no estado. É preciso filtrar só os pedaços (`AIMessageChunk`), ou a resposta aparece duplicada.

Por que SSE e não WebSocket? SSE é HTTP comum, unidirecional (servidor → cliente), passa por proxies e balanceadores sem configuração especial e reconecta sozinho. Chat com uma pergunta por vez não precisa de canal bidirecional. Em Java, é o `Flux<ServerSentEvent<T>>` do WebFlux ou o `SseEmitter` do Spring MVC.

### Uma conversa real com o lab 08

Duas trocas com o `gemma3:4b` em CPU, no índice do lab 03:

| Turno | Mensagem | Pergunta usada na busca | Fontes recuperadas | Tempo |
|---|---|---|---|---|
| 1 | "Posso pedir para uma empresa apagar meus dados?" | (a mesma; primeiro turno não é reescrito) | LGPD art. 18; MCI arts. 10–11; LGPD arts. 58-A–58-B; LGPD arts. 10–11 | 63 s |
| 2 | "E em quanto tempo ela precisa responder?" | "Em quanto tempo a empresa precisa responder ao pedido de exclusão dos meus dados?" | LGPD art. 18; arts. 18–19; art. 7; arts. 15–16 | 77 s |

A reescrita funcionou: sem ela, "E em quanto tempo ela precisa responder?" não tem nada que leve ao art. 18. A resposta, porém, não é perfeita. No turno 1, o modelo atribuiu à LGPD um "art. 11" que veio do trecho do Marco Civil. No turno 2, disse que "não há prazos específicos" para a exclusão, o que está certo para a eliminação (o § 5º do art. 18 remete ao regulamento) e deixa de fora o prazo de 15 dias do art. 19 para a cópia dos dados. Medir essas falhas é o assunto do [módulo 9](../09-avaliacao/index.md). O tempo do turno 2 inclui a chamada extra de reescrita.

## 8.6 Citações numa conversa

- **Numere as fontes por turno** e mande a lista junto da resposta (evento `sources`). O "[1]" do turno 3 é a fonte 1 **do turno 3**.
- Renderize as citações como links ou notas que abrem o trecho original. O lab 08 mostra o trecho ao passar o mouse.
- **Não interprete HTML vindo do modelo** na interface. A página do lab 08 monta a resposta com `textContent` e só transforma `[n]` em elementos; um documento com `<script>` injetado no corpus não vira código no navegador.

## 8.7 Armadilhas comuns

- **Buscar com a mensagem literal** em perguntas de acompanhamento (8.1).
- **Histórico sem limite**: custo e latência crescem a cada turno, até estourar a janela.
- **Colocar os documentos no histórico** (8.3).
- **Memória global** em vez de por conversa: o usuário B vê o contexto do usuário A. O `thread_id` deve vir de uma sessão autenticada, não de um campo que o cliente escolhe livremente (em produção; no lab, é um UUID do navegador).
- **Streaming sem tratamento de erro**: se o modelo falhar no meio, o cliente precisa de um evento de erro, não de uma conexão pendurada.

!!! lab "Na prática"
    O [lab 08](../labs.md#lab-08-chatbot-rag) implementa tudo isso: o grafo `condense → retrieve → generate`, a API FastAPI com SSE e uma página web, com testes que usam modelo e retriever falsos.

## Autoavaliação

??? question "1. Por que buscar com a última mensagem literal falha em perguntas de acompanhamento?"
    Porque a mensagem depende do histórico para ter sentido ("ela", "isso", "e o prazo?"), e o embedding dela não carrega o assunto. A busca recupera documentos de qualquer tema relacionado às poucas palavras presentes.

??? question "2. Qual a diferença entre persistência e janela de memória?"
    Persistência é o que o servidor guarda da conversa (por id, num checkpointer ou banco). Janela é o subconjunto que vai no prompt de cada chamada (últimas N trocas, resumo, mensagens recuperadas). Guardar tudo e mandar pouco é o padrão.

??? question "3. Quando LangGraph vale a complexidade a mais em relação a uma cadeia LCEL?"
    Quando há estado entre chamadas, desvios condicionais, laços (tentar de novo), intervenção humana ou necessidade de retomar a execução. Para um pipeline linear e sem estado, LCEL ou código simples bastam.

??? question "4. Por que mandar as fontes antes dos tokens da resposta?"
    Porque elas ficam prontas depois da busca, antes de o LLM começar a gerar: o usuário já vê de onde a resposta virá, e a interface pode ligar cada "[n]" à fonte conforme os tokens chegam.

??? question "5. Que risco de segurança existe ao renderizar a resposta do modelo como HTML?"
    Um documento do corpus (ou o próprio usuário) pode conter HTML ou JavaScript que o modelo repete na resposta; renderizado como HTML, vira código executando no navegador (XSS). Renderize como texto e só transforme os padrões conhecidos (como `[n]`).

## Referências

- LangChain. [LangGraph — documentação](https://docs.langchain.com/oss/python/langgraph/overview): grafos, persistência (*checkpointers*), streaming.
- LangChain. [Memory em LangGraph](https://docs.langchain.com/oss/python/langgraph/add-memory).
- MDN. [Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events).
- FastAPI. [StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse).
- OWASP. [Cross Site Scripting Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html).
