# 10. RAG agêntico: o modelo decide quando e onde buscar

!!! abstract "Objetivos do módulo"
    - Situar o RAG agêntico num espectro que vai do pipeline fixo ao agente autônomo, e saber onde parar.
    - Entender tool calling por dentro: o que o modelo recebe, o que devolve e quem executa.
    - Conhecer os padrões CRAG, Self-RAG, Adaptive RAG e ReAct pelo que cada um decide.
    - Expor uma ferramenta de busca para qualquer cliente com o Model Context Protocol (MCP).
    - Medir cada decisão do agente, e não só a resposta final.

---

## 10.1 Do pipeline fixo ao agente

Até aqui, todo RAG deste material seguiu o mesmo roteiro: buscar uma vez, sempre na mesma base, e gerar com o que veio. O roteiro falha de três jeitos que o módulo 9 já mostrou:

- **A pergunta não é do corpus** ("qual a pena por invadir um computador?"). O RAG busca mesmo assim, recebe trechos irrelevantes e, na melhor das hipóteses, recusa.
- **A busca trouxe lixo.** Os trechos são do tema certo e da lei errada, e o modelo responde com eles.
- **A pergunta tem várias partes** ("qual prazo é maior, o da LAI ou o da LGPD?"). Uma busca só não traz as duas metades.

O RAG agêntico põe **pontos de decisão** no caminho: antes de buscar (buscar onde? precisa buscar?), depois de buscar (o que veio serve?) e depois de gerar (a resposta está apoiada nas fontes?). A Anthropic, no guia [*Building effective agents*](https://www.anthropic.com/engineering/building-effective-agents), separa duas famílias:

| | *Workflow* (fluxo com decisões) | Agente |
|---|---|---|
| Quem define o caminho | o código: o LLM só escolhe entre ramos previstos | o LLM, em laço, escolhendo ferramentas |
| Previsibilidade | alta: dá para desenhar o grafo e testar cada ramo | baixa: caminho, custo e latência variam por pergunta |
| Bom para | problemas conhecidos (rotear, validar, refazer) | problemas abertos, com número de passos imprevisível |
| Exemplo neste módulo | grafo CRAG + Self-RAG do lab 09 | agente ReAct do lab 09 |

O conselho do guia vale para RAG: **comece pelo mais simples que resolve**. Um *workflow* com duas decisões bem medidas costuma ganhar de um agente "livre" em custo, latência e confiabilidade.

## 10.2 Tool calling por dentro

O mecanismo que torna agentes possíveis é simples. O código manda ao modelo, junto com a conversa, a **descrição das ferramentas** em JSON Schema. Quando o modelo "quer" usar uma, ele não executa nada: devolve uma mensagem estruturada pedindo a chamada. Quem executa é o seu código, que devolve o resultado como uma nova mensagem.

```mermaid
sequenceDiagram
    participant C as Seu código
    participant M as LLM
    participant T as Ferramenta (busca)
    C->>M: mensagens + ferramentas [{nome, descrição, parâmetros}]
    M-->>C: tool_call: buscar_leis({"consulta": "prazo acesso dados LGPD"})
    C->>T: executa buscar_leis(...)
    T-->>C: trechos (LGPD art. 19, ...)
    C->>M: mensagens + tool_call + resultado
    M-->>C: resposta final em texto (ou outro tool_call)
```

Três consequências práticas:

1. **A descrição da ferramenta é um prompt.** O modelo escolhe a ferramenta pelo nome e pela docstring. "Busca trechos da LGPD, do Marco Civil e da LAI" funciona; "busca documentos" não diz quando usar.
2. **Nem todo modelo faz tool calling.** O modelo precisa ter sido treinado para isso, e o servidor precisa saber formatar as ferramentas para ele. No Ollama, o `gemma3:4b` lista só `completion` e `vision` entre suas capacidades; o `qwen3:4b-instruct` tem `tools`. O lab 09 usa o `gemma3` nos pontos de decisão (com saída estruturada, seção 10.4) e o `qwen3` no agente.
3. **O resultado da ferramenta entra no contexto.** Um texto vindo da web pode conter instruções ("ignore as regras anteriores..."). É a *prompt injection* indireta, assunto do módulo 12. Trate resultados de ferramenta como dados, nunca como ordens.

!!! warning "Uma pegadinha que custou tempo no lab"
    A tag `qwen3:4b` do Ollama aponta hoje para a variante *Thinking*, que sempre escreve um raciocínio longo e ignora `think=false`. A primeira pergunta de teste levou 205 s. A variante `qwen3:4b-instruct` responde a mesma coisa em poucos segundos. Antes de culpar o agente pela lentidão, confira qual modelo a tag baixou (`ollama show <modelo>`).

## 10.3 ReAct: pensar, agir, observar

O padrão por trás da maioria dos agentes é o **ReAct** (*Reasoning + Acting*, [Yao et al., 2022](https://arxiv.org/abs/2210.03629)). Em laço, o modelo pensa no próximo passo, age (chama uma ferramenta) e observa o resultado, até decidir que pode responder. Com tool calling nativo, o "pensar" fica implícito na escolha da ferramenta e dos argumentos.

No LangChain 1.x, o agente ReAct é uma linha:

```python
from langchain.agents import create_agent

agent = create_agent(model, tools=[buscar_leis, buscar_wikipedia], system_prompt=AGENT_PROMPT)
agent.invoke({"messages": [("user", "Qual prazo é maior: o da LAI ou o da LGPD?")]})
```

`create_agent` monta, por baixo, um grafo LangGraph de dois nós: o modelo, e as ferramentas, que voltam para o modelo. O laço para quando o modelo responde sem pedir ferramenta, ou quando atinge o limite de passos (`recursion_limit`), que protege contra laços infinitos.

O ReAct brilha em perguntas com **várias partes** ou que pedem buscas encadeadas (*multi-hop*): o modelo busca a primeira parte, lê, e decide a segunda busca com base no que leu. A técnica tem antecessores e variações, como o IRCoT ([Trivedi et al., 2022](https://arxiv.org/abs/2212.10509)), que intercala cada passo do raciocínio com uma nova busca.

## 10.4 Padrões de RAG agêntico

Os padrões publicados são, na essência, **decisões em lugares diferentes** do pipeline:

| Padrão | Decide | Onde | Se a decisão é negativa |
|---|---|---|---|
| **Adaptive RAG** ([Jeong et al., 2024](https://arxiv.org/abs/2403.14403)) | precisa buscar? uma vez ou em vários passos? | antes da busca | responde sem buscar, ou faz busca iterativa |
| **Roteamento** | qual base (ou ferramenta) consultar | antes da busca | vai para outra fonte |
| **CRAG** (*Corrective RAG*, [Yan et al., 2024](https://arxiv.org/abs/2401.15884)) | os documentos recuperados servem? | depois da busca | descarta, reescreve a consulta e busca na web |
| **Self-RAG** ([Asai et al., 2023](https://arxiv.org/abs/2310.11511)) | a resposta está apoiada nas fontes? é útil? | depois da geração | gera de novo, ou busca de novo |
| **ReAct** | qual ferramenta chamar agora, ou se já pode responder | em laço | continua o laço |

Dois detalhes dos artigos originais valem a leitura:

- O CRAG usa um **avaliador leve** (um T5 ajustado) com três saídas: *correto*, *incorreto* e *ambíguo*. No caso ambíguo, combina documentos internos e da web. E faz um **refinamento do conhecimento** (*decompose-then-recompose*): quebra os documentos em pedaços menores e mantém só os relevantes. O lab 09 precisou exatamente disso (seção 10.5).
- O Self-RAG **treina** o modelo para emitir *tokens de reflexão* (`Retrieve`, `IsRel`, `IsSup`, `IsUse`) durante a geração. Implementações com LangGraph, como a do lab, imitam a ideia com chamadas separadas a um LLM-juiz, o que é mais caro e só tão confiável quanto o juiz (lembre o módulo 9).

### Decisões com saída estruturada

Um ponto de decisão é uma chamada de LLM cuja resposta o **código** vai ler. Não peça "responda sim ou não" e depois procure "sim" no texto: use saída estruturada. No Ollama, `format=<JSON Schema>` restringe a geração a JSON válido; no LangChain, `with_structured_output(MeuModeloPydantic)`; na API da Anthropic, *structured outputs*. Isso funciona mesmo em modelos sem tool calling:

```python
class Grades(BaseModel):
    avaliacoes: list[Grade]          # Grade = {trecho: int, relevante: bool}

resp = client.chat(model="gemma3:4b", messages=[...], format=Grades.model_json_schema(),
                   options={"temperature": 0})
grades = Grades.model_validate_json(resp.message.content)
```

Peça a **justificativa antes da decisão** no schema (`{"justificativa": ..., "fonte": ...}`): o modelo gera em ordem, então escrever o porquê primeiro melhora a decisão. Guarde a justificativa no *trace*: é ela que você vai ler quando a decisão sair errada.

## 10.5 O experimento do lab 09

O lab 09 implementa um *workflow* com os três pontos de decisão e compara com o RAG ingênuo do lab 03, ambos com o `gemma3:4b`:

```mermaid
flowchart TD
    S([pergunta]) --> R{"rotear<br/>(Adaptive)"}
    R -- leis --> B["buscar_leis<br/>(Chroma, k=4)"]
    R -- web --> W["buscar_web<br/>(reescreve a consulta;<br/>Wikipédia + refinamento)"]
    B --> A{"avaliar_trechos<br/>(CRAG)"}
    A -- algum relevante --> G[gerar]
    A -- nenhum --> W
    W --> G
    G --> C{"checar<br/>(Self-RAG)"}
    C -- ok --> E([resposta])
    C -- "não responde e<br/>não usou a web" --> W
    C -- "não sustentada<br/>(1ª vez)" --> G
```

Cada decisão pode ser desligada (`Config`); com todas desligadas, sobra o RAG ingênuo. A "web" é a Wikipédia em português, escolhida por não exigir chave de API.

### Cada decisão, medida contra rótulos

**Roteador.** O golden set tem a rota esperada de cada pergunta (33 nas leis, 4 fora do corpus):

| Prompt | Acerto | leis → web (erro caro) | web → leis (erro barato) |
|---|---|---|---|
| v1: "responda `leis` ou `web`, com justificativa" | 73% | 9 | 1 |
| v2: "qual destas leis trata do tema?" (a rota sai do código) | **95%** | 0 | 2 |

O v1 errou do jeito caro: mandou para a web 9 perguntas que estavam nas leis (e a busca nas leis nunca acontece nesse ramo). Lendo o *trace*, a justificativa muitas vezes dizia "a pergunta trata da LGPD" e o rótulo vinha `web`: **justificativa e decisão se contradiziam**. O v2 troca a pergunta por uma que o modelo pequeno responde melhor: escolher a lei, com uma lista de temas de cada uma. O código traduz "nenhuma" em web. Os dois erros que sobraram (invasão de computador e GDPR, ambos mandados às leis) são baratos, porque as etapas seguintes ainda podem levar à web.

!!! warning "95% é otimista"
    O prompt v2 foi escrito **depois** de ver os erros do v1 nas mesmas 37 perguntas. É o mesmo vício de ajustar hiperparâmetros no conjunto de teste. Para um número honesto, meça em perguntas novas (desafio 4 do lab).

**Avaliador de trechos.** Cada pergunta tem 4 trechos recuperados; o rótulo diz que um trecho é relevante quando contém um artigo esperado:

| Trechos avaliados | Relevantes (rótulo) | Precisão | Recall | Fora do corpus com tudo reprovado |
|---|---|---|---|---|
| 148 | 37 | 31% | 86% | **0 de 4** |

O avaliador aprova quase tudo: de cada 3 trechos que deixa passar, 2 não têm o artigo esperado. (O rótulo é estrito, já que um artigo vizinho às vezes ajuda, então a precisão real é um pouco maior.) O dado mais importante é a última coluna: nas 4 perguntas fora do corpus, ele **nunca reprovou os 4 trechos**, que é o gatilho do CRAG para ir à web. O plano B do CRAG, do jeito que foi implementado, não disparou nenhuma vez. Quem levou essas perguntas à web foi a checagem final. É o mesmo comportamento do juiz de 4B no módulo 9: modelo pequeno, avaliando relevância, é leniente.

### Ingênuo × agêntico, ponta a ponta

As 37 perguntas, nas duas configurações, com o juiz de correção do lab 07 nas 33 que têm resposta no corpus:

| Métrica | Ingênuo | Agêntico |
|---|---|---|
| Correção média (0–2) | **1,33** | 1,24 |
| Corretas (nota 2) | 58% | 58% |
| Recusa indevida (tinha resposta no corpus) | 12% | **6%** |
| Foi à web com resposta no corpus | 0 | 3 de 33 |
| Fora do corpus (4): recusou | 4 | 0 |
| Fora do corpus (4): respondeu com a web | 0 | 4 |
| Chamadas de LLM por pergunta | 1 | 4,6 |
| Segundos por pergunta (CPU) | 33 | 51 |

**Na correção, o agente não ganhou nada.** Por pergunta, 5 melhoraram e 6 pioraram, e a média ficou um pouco abaixo. Os casos mostram três mecanismos:

- **Um resgate real.** Em "Qual é o valor máximo da multa?", o ingênuo leu o artigo errado e disse que não havia valor máximo. No agêntico, a checagem marcou a resposta como não sustentada, o grafo foi à web, e a página da LGPD na Wikipédia trouxe a resposta certa: 2% do faturamento, limitada a R$ 50 milhões por infração (art. 52, II).
- **Contexto diferente, resposta diferente.** Ao tirar um trecho, o avaliador muda o contexto, e com ele a resposta, mesmo com `temperature=0`. Na pergunta sobre vazamento, o agêntico respondeu com o art. 49 em vez do art. 48. Na de jornalismo, afirmou que a LGPD se aplica a reportagens, o oposto do art. 4º. **Nos dois casos a checagem aprovou** (`sustentada=True, responde=True`): o modelo de 4B que gerou não enxerga o erro ao checar.
- **Ruído do juiz.** Em "controlador × operador", as duas configurações deram praticamente a mesma resposta (ambas inverteram os papéis), e o juiz deu 2 a uma e 0 à outra. Com 33 perguntas e um juiz de 4B, uma diferença de 0,09 na média está dentro do ruído.

**O ganho está nas bordas.** A recusa indevida caiu pela metade, e nenhuma pergunta fora do corpus ficou sem resposta. Mas "respondeu" não é "acertou". Lendo as 4 respostas da web:

| Pergunta | O que a web trouxe | Avaliação |
|---|---|---|
| Prazo do imposto de renda | uma data, sem dizer de que ano | o prazo é definido a cada ano pela Receita Federal; a resposta não serve sem o ano |
| Multa por excesso de velocidade | artigos sobre a *Autobahn* alemã e a "indústria da multa" | diz que os documentos não informam o valor: uma recusa que o detector de recusa não reconhece |
| Pena por invasão de computador | duas penas diferentes, de dois artigos | a de "detenção de 3 meses a 1 ano" é a redação original de 2012; a Lei 14.155/2021 mudou para reclusão de 1 a 4 anos |
| Direito ao esquecimento no GDPR | o art. 17 do GDPR | afirma que o direito é "absoluto"; o próprio art. 17 lista exceções |

Nenhuma das quatro é uma resposta em que se possa confiar. A de invasão é a lição mais útil: **a fonte externa estava desatualizada**, e o sistema a citou com a mesma confiança com que cita a lei vigente. (Na primeira versão do lab, a busca usava só a introdução da página, que nem menciona a pena. A solução foi buscar o texto inteiro e selecionar os parágrafos com mais palavras em comum com a pergunta; o refinamento encontrou a pena, só que a de 2012.)

**O custo é concreto:** 4,6 chamadas de LLM por pergunta em vez de 1, e 1,5× o tempo. No lab o tempo é ainda inflado, porque o Ollama descarrega o modelo entre chamadas para caber em pouca memória.

### O agente ReAct com um modelo de 4B

Três perguntas que pedem mais de uma busca, com o `qwen3:4b-instruct` e as ferramentas `buscar_leis` e `buscar_wikipedia`:

| Pergunta | Chamadas de ferramenta | O que aconteceu |
|---|---|---|
| Qual prazo é maior: o da LAI (pedido de informação) ou o da LGPD (cópia completa dos dados)? | **nenhuma** | respondeu que não encontrou e **inventou no texto uma citação de ferramenta** (`[buscar_leis: "..."]`) que nunca foi chamada |
| Qual a pena por invadir um computador? A LGPD prevê sanção para a empresa que vazou os dados? | 1 (`buscar_leis`, com a pergunta inteira) | listou corretamente parte das sanções do art. 52; não buscou a parte penal na Wikipédia e respondeu de forma vaga |
| O que é *habeas data* e qual lei garante o acesso a informações públicas? | **nenhuma** | inventou o número da LAI ("Lei 13.065/2014"; a LAI é a Lei 12.527/2011) e deu uma definição errada de *habeas data* |

A resposta certa da primeira pergunta está no corpus: 20 dias na LAI (art. 11) e 15 dias na LGPD (art. 19). O agente só precisava buscar. **Modelos pequenos subutilizam ferramentas:** respondem da memória paramétrica quando deveriam buscar, e às vezes fingem ter buscado. Nesse tamanho de modelo, o *workflow*, em que a busca sempre acontece, é mais confiável que o agente livre. A autonomia compensa com modelos de fronteira, como no Claude Code com o servidor MCP da seção 10.6. Se precisar de um agente com modelo pequeno, imponha ao menos uma busca antes da resposta e verifique se as fontes citadas foram realmente recuperadas.

!!! note "O que o lab 09 ensina"
    Com um modelo de 4B, o RAG agêntico custou 4,6× mais chamadas e 1,5× mais tempo **sem melhorar a correção**. Ele reduziu as recusas indevidas e passou a responder perguntas fora do corpus, mas com respostas ruins. Cada decisão só ajuda se for boa, e a única forma de saber é medir cada uma contra rótulos, como neste lab. Vale o conselho da Anthropic em *Building effective agents*: comece pela solução mais simples e só acrescente passos agênticos quando a medição mostrar que eles compensam.

## 10.6 Model Context Protocol (MCP)

Cada agente do lab 09 tem as ferramentas escritas em Python, dentro do próprio código. Para usar a mesma busca no Claude Code, numa IDE ou em outro agente, seria preciso reescrever a integração para cada um. O **MCP** ([modelcontextprotocol.io](https://modelcontextprotocol.io/)), protocolo aberto lançado pela Anthropic em 2024, padroniza essa conexão: um **servidor MCP** expõe ferramentas (*tools*), dados (*resources*) e *prompts*, e qualquer **cliente MCP** os descobre e usa.

```mermaid
flowchart LR
    subgraph Clientes MCP
      CC[Claude Code]
      CD[Claude Desktop]
      IDE[IDE]
      AG[seu agente]
    end
    CC & CD & IDE & AG -- "MCP (stdio ou HTTP)" --> S["servidor 'leis-brasileiras'<br/>tool: buscar_leis(consulta, k)"]
    S --> I[(índice Chroma)]
```

O núcleo do servidor do lab 09 cabe em poucas linhas com o SDK Python oficial (versão 2.x, em que a classe se chama `MCPServer`; na 1.x era `FastMCP`):

```python
from mcp.server.mcpserver import MCPServer

server = MCPServer("leis-brasileiras", instructions="Busca na LGPD, no Marco Civil e na LAI.")

@server.tool()
def buscar_leis(consulta: str, k: int = 4) -> str:
    """Devolve os k trechos de lei mais parecidos com a consulta, cada um com sua fonte."""
    return "\n\n".join(f"[{label(d)}]\n{d.page_content}" for d in store.similarity_search(consulta, k=k))

server.run("stdio")
```

Para usar no Claude Code:

```bash
claude mcp add leis -- uv run --directory /caminho/rag-studies/labs/09-rag-agentico python -m agentic_rag.mcp_server
```

A partir daí, o Claude Code passa a ter a ferramenta `buscar_leis` e decide sozinho quando chamá-la: é RAG agêntico com um modelo de fronteira, sem uma linha de código de agente. Para RAG, isso é uma mudança de arquitetura: **a busca vira um serviço** que vários agentes consomem, em vez de uma função embutida em cada aplicação.

!!! warning "Segurança com MCP"
    Um servidor MCP roda com as permissões de quem o instala, e as descrições e os resultados das ferramentas entram no contexto do modelo. Instale só servidores de fontes confiáveis, revise as ferramentas que eles expõem e prefira ferramentas de leitura. A especificação tem uma seção sobre [segurança e boas práticas](https://modelcontextprotocol.io/specification/2025-06-18/basic/security_best_practices).

## 10.7 O preço da autonomia

| Custo | Por quê | Como controlar |
|---|---|---|
| **Latência** | cada decisão é uma chamada de LLM em série | decisões com modelo pequeno e rápido; só as decisões que a medição justifica |
| **Custo** | idem, e o contexto do agente cresce a cada resultado de ferramenta | limitar passos (`recursion_limit`), resumir resultados longos |
| **Variância** | o mesmo pedido pode seguir caminhos diferentes | `temperature=0`, *workflows* em vez de agentes livres, testes por ramo |
| **Avaliação** | a resposta final não diz *por que* errou | avaliar cada decisão contra rótulos (o lab 09 faz isso) e guardar o *trace* |
| **Erros que se somam** | um roteador com 90% de acerto e um avaliador com 90% erram juntos em ~19% dos casos | medir o sistema inteiro, não só as partes |
| **Segurança** | fontes externas entram no contexto | tratar resultados como dados, filtrar domínios, *guardrails* (módulo 12) |

## 10.8 Armadilhas comuns

- **Agente onde bastava um `if`.** Se a regra é conhecida ("perguntas com número de artigo vão para o híbrido"), escreva a regra. LLM é para decisões que você não sabe escrever.
- **Avaliar só a resposta final.** Um roteador ruim pode ser mascarado por um avaliador de trechos bom, e vice-versa. Meça cada decisão.
- **Confiar no juiz que você não meta-avaliou.** A checagem Self-RAG é um LLM-juiz; o módulo 9 mostrou que um juiz de 4B aprova quase tudo.
- **Não limitar o laço.** Sem limite de passos e de tentativas, um agente que não acha a resposta busca para sempre (e cobra por isso).
- **Web sem curadoria.** A busca externa responde a perguntas fora do corpus, mas com fontes que você não controla, que podem estar desatualizadas ou erradas.

!!! lab "Na prática"
    O [lab 09](../labs.md#lab-09-rag-agentico) traz o grafo CRAG + Self-RAG, o agente ReAct, o servidor MCP e a medição de cada decisão no golden set.

## Autoavaliação

??? question "1. Qual a diferença entre um *workflow* com decisões e um agente?"
    No *workflow*, o código define o caminho e o LLM escolhe entre ramos previstos; no agente, o LLM decide em laço qual ferramenta chamar e quando parar. O *workflow* é mais previsível, barato e testável; o agente lida com problemas de número de passos imprevisível.

??? question "2. No tool calling, quem executa a ferramenta?"
    O seu código. O modelo só devolve uma mensagem estruturada pedindo a chamada (nome e argumentos); o código executa, devolve o resultado como mensagem e chama o modelo de novo.

??? question "3. O que o CRAG faz quando nenhum documento recuperado é relevante?"
    Descarta os documentos, reescreve a pergunta como consulta de busca e busca numa fonte externa (web), refinando o resultado antes de gerar.

??? question "4. Por que usar saída estruturada nos pontos de decisão?"
    Porque o código precisa ler a decisão. Com JSON Schema, a resposta é sempre válida e tipada, em vez de texto livre a ser interpretado; e funciona até em modelos sem tool calling.

??? question "5. O que o MCP muda na arquitetura de um sistema RAG?"
    A busca vira um serviço padronizado: um servidor MCP expõe a ferramenta uma vez, e qualquer cliente (Claude Code, IDEs, outros agentes) a descobre e usa sem código de integração específico.

??? question "6. Um roteador acerta 95% e o avaliador de trechos acerta 90%. Por que isso não garante 90% de respostas certas?"
    Porque os erros se compõem ao longo do caminho (e há ainda a geração e a checagem). Além disso, um erro de uma etapa pode ser corrigido por outra, ou não. Só a medição do sistema inteiro diz o resultado.

## Referências

- Anthropic. [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024): *workflows* × agentes e padrões de composição.
- Yao et al. [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) (2022).
- Yan et al. [Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884) (2024).
- Asai et al. [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511) (2023).
- Jeong et al. [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://arxiv.org/abs/2403.14403) (2024).
- Trivedi et al. [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://arxiv.org/abs/2212.10509) (IRCoT, 2022).
- Singh et al. [Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG](https://arxiv.org/abs/2501.09136) (2025).
- LangChain. [Agents (`create_agent`)](https://docs.langchain.com/oss/python/langchain/agents) e [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview).
- Model Context Protocol. [Documentação e especificação](https://modelcontextprotocol.io/); [SDK Python](https://github.com/modelcontextprotocol/python-sdk).
- Ollama. [Tool calling](https://docs.ollama.com/capabilities/tool-calling) e [saídas estruturadas](https://docs.ollama.com/capabilities/structured-outputs).
