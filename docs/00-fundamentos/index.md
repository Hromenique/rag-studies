# 0. Fundamentos de LLM para quem vai construir RAG

!!! abstract "Objetivos do módulo"
    Ao final você deve conseguir:

    - explicar o que um LLM realmente faz (prever o próximo token) e por que isso gera **alucinação**;
    - raciocinar sobre **tokens, janela de contexto, latência e custo** como restrições de engenharia;
    - decidir entre **prompting, RAG, fine-tuning e long context** para um problema concreto.

Você não precisa saber treinar um modelo para construir RAG — mas precisa de um **modelo mental correto** do componente que está integrando. Pense neste módulo como ler o contrato de uma API antes de chamá-la.

---

## 0.1 O que um LLM faz, em uma frase

> Um LLM (*Large Language Model*) é uma função que recebe uma sequência de **tokens** e devolve uma **distribuição de probabilidade** sobre qual é o próximo token.

Gerar texto é chamar essa função em loop: escolhe-se um token da distribuição, ele é anexado à entrada, e repete-se (geração **autorregressiva**).

```mermaid
flowchart LR
    A["Entrada (tokens)<br/>'A capital do Brasil é'"] --> M["LLM<br/>(Transformer)"]
    M --> D["Distribuição<br/>' Brasília' 0.92<br/>' a' 0.03<br/>' uma' 0.01 ..."]
    D --> S{"Amostragem"}
    S --> T["' Brasília'"]
    T -. "anexa e repete" .-> A
```

Duas consequências importantes para RAG:

1. **O modelo não "consulta" nada.** O conhecimento está comprimido nos pesos (parâmetros) aprendidos no treino. Não há índice, não há banco de dados, não há fonte. Se a resposta certa é rara ou posterior ao treino, a distribuição simplesmente não a favorece.
2. **O modelo sempre produz algo plausível.** A função não tem um "não sei" embutido: ela devolve o token mais provável *dado o texto*, e texto fluente e confiante é muito provável. Isso é a raiz da **alucinação**.

!!! info "Analogia para engenheiros"
    Um LLM é como um *autocomplete* com uma memória gigantesca e com perdas — um "zip" com perdas da internet. Ele reconstrói o que parece certo, não o que está armazenado. RAG é a decisão arquitetural de **não confiar nessa memória** para fatos e passar os fatos certos na entrada.

### A arquitetura Transformer (o mínimo necessário)

Quase todos os LLMs atuais são *decoder-only Transformers* ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)). O que importa para nós:

- **Atenção (*self-attention*)**: cada token "olha" para todos os tokens anteriores da janela e decide quanto cada um importa. É assim que o modelo usa o **contexto** que você fornece — e é por isso que colocar documentos relevantes no prompt funciona.
- **Custo quadrático**: a atenção clássica compara todos os pares de tokens, então custo e memória crescem rápido com o tamanho da entrada. Há muitas otimizações hoje, mas a intuição "mais contexto = mais caro e mais lento" continua válida.
- **Encoders vs decoders**: os modelos de *embedding* que veremos no módulo 2 costumam ser *encoders* (lêem a frase inteira de uma vez e produzem um vetor), enquanto o LLM que gera a resposta é um *decoder*. São peças diferentes do mesmo pipeline.

!!! tip "Para se aprofundar visualmente"
    - [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/)
    - [But what is a GPT? — 3Blue1Brown (vídeo)](https://www.youtube.com/watch?v=wjZofJX0v4M)
    - [Intro to Large Language Models — Andrej Karpathy (vídeo, 1h)](https://www.youtube.com/watch?v=zjkBMFhNj_g)

---

## 0.2 Tokens: a unidade de tudo

O LLM não vê caracteres nem palavras: vê **tokens**, pedaços de texto definidos por um *tokenizer* (normalmente variações de BPE — *Byte Pair Encoding*). Uma regra de bolso para inglês é ~4 caracteres por token; **português costuma gastar mais tokens por palavra** porque os tokenizers são treinados com mais texto em inglês.

```text
"Retrieval-Augmented Generation"   → ["Retrie", "val", "-", "Aug", "mented", " Generation"]   (ilustrativo)
"Geração aumentada por recuperação" → ["Ger", "ação", " aument", "ada", " por", " recuper", "ação"]  (ilustrativo)
```

Tokens importam porque **tudo é medido e cobrado em tokens**:

| Grandeza | Medida em | Por que importa em RAG |
|---|---|---|
| Janela de contexto | tokens | limita quantos trechos (chunks) cabem no prompt |
| Preço | US$ por milhão de tokens de entrada e de saída | cada chunk recuperado é pago em toda pergunta |
| Latência | tempo até o 1º token + tokens/segundo | mais contexto → mais tempo de processamento da entrada |
| Limites de taxa | tokens por minuto | ingestão e avaliação em lote batem nesses limites |

!!! warning "Não conte tokens com `len(texto.split())`"
    Cada família de modelo tem o próprio tokenizer. Para Claude, use o endpoint de contagem de tokens da API (`client.messages.count_tokens(...)`). Para modelos abertos, use o tokenizer do próprio modelo (`AutoTokenizer` do Hugging Face). Medir errado leva a chunks que estouram o limite do modelo de embedding sem você perceber (o excesso é **truncado silenciosamente**).

---

## 0.3 Janela de contexto, latência e custo

A **janela de contexto** é o número máximo de tokens (entrada + saída) que o modelo processa em uma chamada. Ela cresceu muito: modelos de 2023 tinham 4k–32k tokens; hoje modelos de ponta como a família Claude atual chegam a **1 milhão de tokens** (~750 mil palavras, alguns livros inteiros).

Isso leva à pergunta inevitável: *"se cabe tudo no contexto, para que RAG?"*. A resposta é uma conta de engenharia. O gráfico abaixo usa o preço de tabela de um modelo de ponta (US$ 4 por milhão de tokens de entrada; ver a [página de preços](https://platform.claude.com/docs/en/about-claude/pricing) atualizada) para comparar o **custo de entrada por pergunta**:

<figure markdown="span">
  ![Custo por pergunta: long context vs RAG](../assets/img/m00-custo-contexto.png){ width="720" }
  <figcaption>Custo de entrada por pergunta em função de quantos tokens você coloca no prompt. Gerado por <code>docs/assets/scripts/m00_custo_contexto.py</code>.</figcaption>
</figure>

Mandar 800 mil tokens de documentos **em toda pergunta** custa ordens de grandeza mais que mandar os 5 mil tokens mais relevantes. *Prompt caching* (reaproveitar um prefixo idêntico entre chamadas) reduz bastante o custo de long context, mas não resolve tudo:

- **Escala**: sua base de conhecimento raramente é de 1M tokens. Wikis corporativas, tickets, contratos e código passam fácil de bilhões de tokens.
- **Latência**: processar centenas de milhares de tokens leva segundos a dezenas de segundos antes do primeiro token de resposta.
- **Qualidade**: modelos usam pior a informação perdida no meio de contextos longos — o fenômeno *lost in the middle* ([Liu et al., 2023](https://arxiv.org/abs/2307.03172)). Modelos recentes melhoraram muito, mas ruído no contexto ainda atrapalha.
- **Permissões e atualização**: cada usuário só pode ver certos documentos, e os documentos mudam. Recuperar por pergunta resolve isso naturalmente.

!!! success "Conclusão prática"
    Long context e RAG são **complementares**. Long context permite recuperar *mais e maiores* trechos (até documentos inteiros) e ser menos agressivo no corte; RAG decide *o quê* entra. Estudos que comparam as duas abordagens chegam a resultados parecidos: long context ganha em qualidade quando cabe e o orçamento permite; RAG ganha em custo, e roteamentos híbridos pegam o melhor dos dois ([Li et al., 2024](https://arxiv.org/abs/2407.16833)).

---

## 0.4 Parâmetros de geração

| Parâmetro | O que faz | Recomendação em RAG |
|---|---|---|
| `max_tokens` | limite de tokens de **saída** | generoso o suficiente para não cortar a resposta |
| `system` | instruções persistentes (papel, regras, formato) | onde ficam as regras "responda só com base no contexto" |
| `temperature` / `top_p` | aleatoriedade da amostragem | em modelos antigos usava-se valor baixo para respostas factuais; **nos modelos Claude atuais esses parâmetros não são mais aceitos** — controle o comportamento pelo prompt |
| *effort* / *thinking* | quanto o modelo "pensa" antes de responder | modelos atuais raciocinam internamente; mais esforço ajuda em perguntas que exigem combinar vários trechos, custa mais tokens e tempo |
| `stop_reason` | por que a geração terminou | trate `max_tokens` (resposta cortada) e `refusal` (recusa) explicitamente |

!!! note "Por que mencionar parâmetros que não existem mais?"
    Muitos tutoriais (inclusive de 2024–2025) mostram `temperature=0` como "boa prática de RAG". Você vai encontrar isso em código legado e cursos. Saiba o motivo (reduzir variação) e saiba que, nos modelos atuais, o caminho é instrução clara + saída estruturada + avaliação.

---

## 0.5 Alucinação: o problema que o RAG ataca

**Alucinação** é quando o modelo gera conteúdo fluente, confiante e **não sustentado** pelos fatos (ou pelo contexto fornecido). Uma taxonomia útil ([Huang et al., 2023](https://arxiv.org/abs/2311.05232)):

- **Factualidade**: contradiz fatos do mundo ("a LGPD foi sancionada em 2020" — foi em 2018).
- **Fidelidade (*faithfulness*)**: contradiz ou extrapola o **contexto fornecido** — a forma mais relevante para RAG, porque o modelo pode alucinar *mesmo com o documento certo no prompt*.

Por que acontece:

- **Conhecimento de cauda longa**: fatos que aparecem poucas vezes no treino são mal memorizados ([Kandpal et al., 2022](https://arxiv.org/abs/2211.08411)). Políticas internas da sua empresa aparecem **zero** vezes.
- **Data de corte**: nada depois do treino existe para o modelo.
- **Pressão por responder**: o objetivo de treino premia texto plausível; o ajuste fino com feedback humano reduz mas não elimina isso.

RAG ataca as três causas **trocando memória por leitura**: em vez de perguntar "o que você lembra sobre X?", perguntamos "dado este texto sobre X, responda". Ainda assim, RAG **não elimina** alucinação — ela muda de natureza: a recuperação pode trazer o trecho errado, ou o modelo pode ignorar/extrapolar o trecho certo. Por isso avaliação (módulo 9) é parte central do assunto.

---

## 0.6 Como dar conhecimento novo a um LLM: as quatro opções

```mermaid
flowchart TD
    Q{"O que falta ao modelo?"} -->|"Comportamento, formato, tom"| P["Prompt engineering<br/>(instruções + exemplos)"]
    Q -->|"Fatos específicos, mutáveis,<br/>com fonte e permissão"| R["RAG<br/>(recuperar e injetar no prompt)"]
    Q -->|"Habilidade/estilo estável<br/>difícil de descrever em prompt"| F["Fine-tuning<br/>(ajustar os pesos)"]
    Q -->|"Poucos documentos,<br/>cabem na janela"| L["Long context<br/>(colocar tudo no prompt + cache)"]
    R -.combina com.-> P
    F -.combina com.-> R
    L -.combina com.-> R
```

| Critério | Prompt | RAG | Fine-tuning | Long context |
|---|---|---|---|---|
| Ensina **fatos** novos | ❌ (só os que cabem no prompt) | ✅ | ⚠️ fraco e caro ([Ovadia et al., 2023](https://arxiv.org/abs/2312.05934)) | ✅ |
| Atualização dos dados | imediata | **imediata** (reindexar) | novo treino | imediata |
| Cita a fonte | — | ✅ | ❌ | ✅ |
| Respeita permissões por usuário | — | ✅ (filtro na busca) | ❌ | ⚠️ (montar contexto por usuário) |
| Custo por pergunta | baixo | baixo/médio | baixo | **alto** sem cache |
| Custo inicial | nenhum | pipeline de ingestão | dataset + treino + avaliação | nenhum |
| Escala do conhecimento | KB | **TB** | limitado | até ~1M tokens |

!!! warning "Fine-tuning não é o jeito de \"ensinar a base de conhecimento\""
    É um equívoco comum. Fine-tuning é bom para **forma** (formato de saída, estilo, uma tarefa específica) e ruim para **fatos**: o modelo aprende fatos novos devagar e pode até passar a alucinar mais ([Gekhman et al., 2024](https://arxiv.org/abs/2405.05904)). Para fatos, use RAG; para forma, prompt primeiro e fine-tuning só se o prompt não bastar.

---

## 0.7 Chamando um LLM em código

Os labs aceitam dois provedores, trocados pela variável `RAG_LLM_PROVIDER`:

- **Ollama (padrão)**: modelos abertos rodando **na sua máquina**, sem custo e sem chave. O padrão é o `gemma3:4b`.
- **Anthropic (opcional)**: Claude via API. Qualidade de ponta, mas exige uma conta no [Claude Console](https://platform.claude.com) com créditos de API (separada da assinatura do claude.ai).

=== "Ollama (local)"

    ```python
    import ollama

    client = ollama.Client()  # http://localhost:11434 por padrão

    response = client.chat(
        model="gemma3:4b",
        messages=[
            {"role": "system", "content": "Você responde em português do Brasil, de forma objetiva."},
            {"role": "user", "content": "O que é a LGPD?"},
        ],
        options={"num_ctx": 8192, "num_predict": 1024},  # janela de contexto e teto de saída
    )

    print(response.message.content)
    print(response.done_reason)                                # stop, length...
    print(response.prompt_eval_count, response.eval_count)     # tokens de entrada e de saída
    ```

=== "Anthropic (API)"

    ```python
    import anthropic

    client = anthropic.Anthropic()  # lê a credencial do ambiente (ANTHROPIC_API_KEY)

    response = client.messages.create(
        model="claude-opus-5-5",
        max_tokens=16000,
        system="Você responde em português do Brasil, de forma objetiva.",
        messages=[{"role": "user", "content": "O que é a LGPD?"}],
    )

    for block in response.content:          # a resposta é uma lista de blocos tipados
        if block.type == "text":
            print(block.text)

    print(response.stop_reason)             # end_turn, max_tokens, refusal...
    print(response.usage.input_tokens, response.usage.output_tokens)
    ```

Pontos que um dev Java/JS deve notar:

- As duas APIs são **sem estado**: o histórico da conversa é enviado inteiro a cada chamada. "Memória" de chatbot é responsabilidade sua (módulo 8).
- O formato de **mensagens com papéis** (`system`, `user`, `assistant`) é o mesmo em todo o mercado; trocar de provedor é trocar o cliente, não o raciocínio.
- Ambas devolvem a **contagem de tokens** e o **motivo de parada**. Registre os dois desde o primeiro dia: são suas métricas de custo e de respostas cortadas.

!!! warning "A janela de contexto do Ollama é configurada por você"
    O Ollama aloca uma janela (`num_ctx`) menor que o máximo do modelo, para economizar memória. Se o prompt passar dela, **o começo é descartado em silêncio**, e o começo é onde estão as instruções e os primeiros documentos. Em RAG, sempre fixe `num_ctx` acima do tamanho do seu prompt.

### Modelo local × modelo de ponta

| | Modelo local pequeno (~4B, CPU/GPU doméstica) | Modelo de ponta via API |
|---|---|---|
| Custo por pergunta | zero (só energia) | centavos |
| Privacidade | dados não saem da máquina | dados vão para o provedor |
| Velocidade | de segundos (GPU, Apple Silicon) a ~1 min (CPU) | segundos |
| Seguir instruções e citar corretamente | **frágil** | robusto |
| Combinar informação de vários trechos | fraco | forte |

O lab 02 mostra na prática a fragilidade do modelo pequeno: com o trecho certo no contexto, ele às vezes cita o artigo errado. Isso não invalida o modelo local para estudar. Pelo contrário: torna visíveis os modos de falha que a avaliação (módulo 9) precisa pegar.

---

## 0.8 Armadilhas comuns

- **Confiar no conhecimento interno para fatos do seu domínio.** Se a resposta precisa ser verificável, ela precisa vir de um documento.
- **Medir tamanho de texto em caracteres ou palavras** em vez de tokens do modelo certo.
- **Achar que "colocar tudo no contexto" é grátis** porque a janela comporta.
- **Tratar a resposta do modelo como determinística.** Mesmo prompt pode gerar respostas diferentes; avalie com vários exemplos, não com um "funcionou aqui".

---

## Autoavaliação

??? question "1. Por que um LLM alucina mesmo quando é muito bom?"
    Porque ele é treinado para gerar o texto **mais plausível**, não o **verdadeiro**, e não tem mecanismo para consultar fontes ou expressar incerteza por padrão. Quando o fato é raro, recente ou privado, o texto plausível não é o correto.

??? question "2. Sua base tem 300 páginas de manuais (~200k tokens) e recebe 10 mil perguntas por dia. Long context ou RAG?"
    Cabe na janela, então long context é *viável*, mas 10 mil × 200k = 2 bilhões de tokens de entrada por dia. Mesmo com cache, RAG com ~5k tokens por pergunta é ordens de grandeza mais barato e mais rápido. Um bom desenho: RAG com chunks generosos, e long context como alternativa para perguntas que exigem visão do documento todo.

??? question "3. Um colega propõe fazer fine-tuning do modelo com as políticas de RH para o chatbot interno. Qual sua objeção?"
    Fine-tuning ensina fatos mal, não cita fonte, não respeita permissões e exige retreinar a cada mudança de política. RAG resolve tudo isso. Fine-tuning só entraria depois, e se houvesse uma necessidade de **forma** que o prompt não resolve.

??? question "4. O que significa `stop_reason == \"max_tokens\"` e por que importa?"
    A resposta foi cortada pelo limite de saída. Em RAG isso pode gerar respostas incompletas ou citações faltando; trate aumentando `max_tokens` ou sinalizando ao usuário.

---

## Referências

- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — o artigo que cunhou o termo RAG.
- Liu et al. (2023). [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172).
- Huang et al. (2023). [A Survey on Hallucination in Large Language Models](https://arxiv.org/abs/2311.05232).
- Ovadia et al. (2023). [Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs](https://arxiv.org/abs/2312.05934).
- Li et al. (2024). [Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach](https://arxiv.org/abs/2407.16833).
- Chip Huyen (2025). *AI Engineering* (O'Reilly) — capítulos sobre fundamentos de modelos e RAG.
- Anthropic. [Documentação da API Claude](https://platform.claude.com/docs).
