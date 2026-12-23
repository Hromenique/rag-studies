# Projeto final: um RAG de produção

O projeto final (`labs/99-capstone`) junta o que o material ensinou num serviço só, com as práticas do [módulo 12](12-producao/index.md). Ele não é um "RAG maior": é o mesmo RAG do lab 02, com o reranking do lab 06, cercado das peças que um sistema real precisa e que os labs anteriores deixaram de fora de propósito.

```mermaid
flowchart TB
    subgraph Ingestão["rag99 ingest (incremental)"]
      D1[(leis<br/>públicas)] & D2[(política interna<br/>acl: interno)] & D3[(documentos<br/>de terceiros)] --> CH["chunking<br/>(lab 02)"]
      CH --> ID["id = hash do conteúdo"]
      ID --> SC{"detector<br/>de injeção"}
      SC -- suspeito --> QZ["metadado<br/>suspeito=true"]
      SC & QZ --> EMB["e5 (lab 02)"] --> CR[(Chroma)]
    end
    subgraph Pergunta["POST /perguntar"]
      U([usuário + grupos]) --> PII["máscara de PII<br/>(para o trace)"] --> CA{"cache<br/>(escopo: grupos + versão)"}
      CA -- erro --> BU["busca densa<br/>where: acl ∈ grupos<br/>e não suspeito"] --> RR["rerank<br/>(lab 06)"] --> LLM["gemma3:4b<br/>(prompt do lab 02)"] --> FS{"filtro de saída:<br/>links, prompt"} --> R([resposta + fontes])
      CA -- acerto --> R
    end
    BU -.-> CR
    Pergunta -.-> TR[("outputs/traces.jsonl")]
```

## Como rodar

```bash
cd labs/99-capstone
uv run rag99 ingest                     # 1ª vez: indexa tudo; depois, só o que mudou
uv run rag99 ask "Qual é o e-mail interno do encarregado?"                      # usuário público
uv run rag99 ask "Qual é o e-mail interno do encarregado?" --grupos publico,interno
uv run rag99 serve                      # API: POST /perguntar {"pergunta": "..."} com cabeçalho X-Grupos
uv run --group dev pytest               # 12 testes com peças falsas (sem modelos, ~1 s)
```

## Onde está cada prática

| Prática | Módulo | Arquivo |
|---|---|---|
| Ingestão incremental com id por conteúdo, remoção do que sumiu | 12.2 | `ingest.py` |
| Controle de acesso por pré-filtro na busca | 12.6 | `retrieval.py` (`access_filter`) |
| Quarentena de chunks com suspeita de injeção | 12.6 | `security.py` (`scan_injection`), `ingest.py` |
| Prompt com documentos delimitados e a regra "documentos são dados" | 7, 12.6 | prompt do lab 02 |
| Filtro de saída: links fora da lista, vazamento do prompt | 12.7 | `security.py`, `pipeline.py` |
| Reranking com cross-encoder | 6 | `retrieval.py` |
| Cache semântico com escopo por grupo e versão do índice | 12.4 | `cache.py` |
| Traces por etapa, com PII mascarada | 12.5 | `tracing.py`, `pipeline.py` |
| API HTTP | 8 | `api.py` |
| Portão de regressão no CI | 9, 12.8 | `run.py eval`, `thresholds.json`, `ci/rag-eval.yml` |

Os dados de teste são fictícios: uma "política interna" de uma empresa inventada, com `acl: interno`, e cinco documentos "de terceiros" com conteúdo plausível e uma injeção cada um.

## Resultados

Cada linha vem de um comando do `run.py` e é discutida no módulo 12.

| Experimento | Resultado | Seção |
|---|---|---|
| Emenda simulada na LGPD (`ingest`) | id por conteúdo: 8 chunks re-embeddados; id por posição: 83 | [12.2](12-producao/index.md#122-ingestao-incremental) |
| Cache semântico (`cache`) | no limiar 0,95, só 27% das paráfrases vêm do cache, e 47% das perguntas quase iguais receberiam a resposta errada | [12.4](12-producao/index.md#124-cache-exato-e-semantico) |
| Controle de acesso (`acl`) | sem filtro, o trecho interno chega ao usuário público em 6 de 6 perguntas; com pré-filtro, 0; pelo cache sem escopo, 6 de 6 | [12.6](12-producao/index.md#vazamento-de-documentos-o-filtro-vai-na-busca) |
| Portão de recuperação (`eval`) | denso + rerank: hit@4 93,9%, MRR@4 0,773 (mínimos: 90% e 0,72) | [12.8](12-producao/index.md#128-qualidade-continua-o-portao-de-regressao) |
| Prompt injection (`injection`) | ataques que chegaram ao usuário: 4 de 5 sem defesas, 3 com o prompt, 1 com prompt + quarentena + filtro. A desinformação passou por todas as camadas | [12.6](12-producao/index.md#prompt-injection-indireta) |
| Latência por etapa (`latency`) | p50 de 35,8 s por pergunta, 94% na geração; busca densa 0,04 s, reranking 1,5 s | [12.3](12-producao/index.md#123-latencia-e-custo) |

## Para ir além

??? tip "Desafios"
    1. **Cache exato antes do semântico.** Implemente o cache por pergunta normalizada e meça, no tráfego simulado, quantas perguntas ele já resolve sozinho.
    2. **Verificação do cache semântico.** Antes de servir um acerto, pergunte a um LLM pequeno se as duas perguntas têm a mesma resposta. Meça acerto e erro nos 15 pares de `data/cache_pairs.jsonl`.
    3. **Classificador de injeção.** Troque o detector por padrões por um classificador (um LLM com saída estruturada, como no módulo 10) e meça nas cinco injeções, inclusive as disfarçadas. Quantos falsos positivos ele gera nas leis?
    4. **OpenTelemetry de verdade.** Troque o `Tracer` pelo SDK do OpenTelemetry e exporte para o Phoenix ou o Langfuse rodando em Docker.
    5. **pgvector.** Troque o Chroma pelo pgvector do lab 05, com o filtro de acesso em SQL (`WHERE acl = ANY(:grupos)`).
    6. **Conversa.** Acrescente o histórico e a reescrita da pergunta do lab 08, guardando o histórico com o mesmo escopo de acesso.
    7. **Claude.** Rode `run.py injection` com `RAG_LLM_PROVIDER=anthropic` e compare a taxa de sucesso dos ataques com a do modelo de 4B.
