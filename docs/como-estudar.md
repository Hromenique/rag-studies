# Como estudar com este material

## Roteiro sugerido por módulo

1. **Leia o módulo** com calma. Os diagramas valem tanto quanto o texto.
2. **Responda a autoavaliação** sem olhar a resposta. Se errar, releia a seção.
3. **Faça o lab correspondente**: rode, leia o código, depois **quebre de propósito** (mude parâmetros, remova um passo) e observe o efeito.
4. **Leia 1 ou 2 referências** marcadas no fim do módulo, de preferência o artigo original da técnica.

Ritmo sugerido: 1 a 2 módulos por semana, cada um com seu lab, somando de 4 a 8 horas por semana.

## Preparando o ambiente

Tudo roda na sua máquina (macOS, Linux ou Windows), sem chave de API.

```bash
# 1. uv (gerenciador de pacotes/ambientes Python)
curl -LsSf https://astral.sh/uv/install.sh | sh     # Windows: veja docs.astral.sh/uv

# 2. Ollama (LLM local): instale pelo instalador de https://ollama.com e baixe o modelo
ollama pull gemma3:4b

# 3. dependências do site e dos labs (na raiz do repositório)
uv sync --all-packages --all-groups

# 4. corpus de estudo (leis em português); --pdf baixa também os PDFs oficiais (lab 03)
uv run python datasets/scripts/download_corpus.py --pdf
```

O lab 05 usa **Docker** (com Docker Compose) para subir PostgreSQL + pgvector e Qdrant. Os outros labs não precisam dele.

O lab 11 (bônus, em Java) precisa de **JDK 21+** e **Maven 3.9+** (`sdk install java` e `sdk install maven` com o [SDKMAN!](https://sdkman.io/), ou o gerenciador de pacotes do seu sistema). Ele fica fora do workspace do `uv` e é rodado com `mvn` de dentro da pasta do lab.

No macOS e no Windows, o Ollama fica rodando como serviço em `http://localhost:11434`. No Linux, rode `ollama serve` se o instalador não tiver criado o serviço. Se o servidor estiver em outra máquina ou porta, use `export OLLAMA_HOST=http://host:porta`.

!!! tip "GPU"
    O Ollama usa a GPU sozinho (Apple Silicon ou NVIDIA). Os embeddings usam o PyTorch, que o `pyproject.toml` da raiz fixa na versão **CPU** para economizar ~3 GB de download. Se você tem GPU NVIDIA, remova os blocos `[[tool.uv.index]]` e `[tool.uv.sources]` do `pyproject.toml` da raiz e rode `uv sync` de novo. No Mac, não é preciso mudar nada.

### Escolhendo o LLM

| Variável | Padrão | Opções |
|---|---|---|
| `RAG_LLM_PROVIDER` | `ollama` | `ollama` ou `anthropic` |
| `RAG_LLM_MODEL` | `gemma3:4b` (Ollama) / `claude-opus-5-5` (Anthropic) | qualquer modelo do provedor |
| `RAG_OLLAMA_NUM_CTX` | `8192` | janela de contexto alocada pelo Ollama |
| `RAG_OLLAMA_NUM_PREDICT` | `1024` | teto de tokens de saída |

!!! warning "Pouca memória (8 GB ou menos)"
    O Ollama pode reservar contexto para várias requisições em paralelo e manter mais de um modelo carregado, por exemplo o mesmo modelo com duas janelas (`num_ctx`) diferentes, como acontece ao rodar os labs 06 e 07 em sequência. Numa máquina de 7,5 GB, isso levou o processo do modelo a 6,4 GB e o sistema o matou por falta de memória (o erro aparece como "model runner has unexpectedly stopped"). Para evitar, suba o servidor assim:

    ```bash
    OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 ollama serve
    ```

    Se mesmo assim a memória do processo crescer a cada pergunta até o sistema matá-lo, o culpado são os *context checkpoints* que o runner guarda para modelos com atenção de janela deslizante, como o gemma3 (até 32 por conversa, ~100 MB cada com prompts de RAG). Acrescente `OLLAMA_KEEP_ALIVE=0`: o modelo é descarregado depois de cada requisição, o que libera a memória e custa ~7 s de recarga por pergunta numa CPU.

    No macOS e no Windows, onde o Ollama roda como aplicativo, defina essas variáveis de ambiente do sistema e reinicie o Ollama.

Com GPU ou Apple Silicon, vale testar modelos maiores, que seguem instruções e citam bem melhor: `ollama pull gemma3:12b` e `export RAG_LLM_MODEL=gemma3:12b`. Confira antes se o modelo cabe na memória da sua máquina.

Para usar o Claude, é preciso uma conta no [Claude Console](https://platform.claude.com) com créditos de API. Ela é separada da assinatura do claude.ai: os planos Free e Pro não incluem API; Max, Ultra e Team trazem créditos mensais, resgatados no claude.ai. Depois, `export RAG_LLM_PROVIDER=anthropic` e `export ANTHROPIC_API_KEY=...`.

!!! warning "Nunca versione credenciais"
    O `.gitignore` já ignora `.env`. Use variáveis de ambiente ou o gerenciador de segredos do seu ambiente.

## Lendo o material

```bash
uv run --group docs mkdocs serve -a 0.0.0.0:8000
# abra http://localhost:8000
```

!!! tip "Rodando numa sandbox Docker"
    Publique a porta no host com `sbx port publish <nome-da-sandbox> 8000:8000`.

## Rodando os labs

Cada lab tem um `README.md` com instruções. Em geral:

```bash
cd labs/02-rag-do-zero
uv run rag02 index
uv run rag02 ask "Quais são os direitos do titular de dados?"
```

Os experimentos exploratórios (como o lab 01) estão em scripts Python no formato *percent* (`# %%`). O VS Code e o PyCharm os rodam célula a célula, como um notebook. Para gerar um `.ipynb`:

```bash
uv run --group dev jupytext --to notebook labs/01-embeddings-playground/playground.py
```

## Desempenho e custos

- **Embeddings** rodam localmente, sem custo. Na primeira execução, o modelo (~470 MB) é baixado do Hugging Face.
- **LLM local**: sem custo. O tempo depende do hardware. Medido numa máquina só com CPU (12 núcleos, sem GPU), o `gemma3:4b` processa o prompt a ~75 tokens/s e gera a ~5 tokens/s: **~35 s por pergunta** do lab 02. Com GPU ou Apple Silicon, espere poucos segundos.
- **Claude** (opcional): uma pergunta do lab 02 envia ~1,5 a 2 mil tokens. No preço de tabela, isso dá cerca de US$ 0,02 com o Opus 5.5 e menos de US$ 0,001 com o Haiku 5.5.
- Os comandos `search` e `eval` **não** chamam o LLM: use-os à vontade para experimentar com a recuperação.
