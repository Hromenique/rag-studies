# Lab 01: Embeddings Playground

São experimentos curtos sobre embeddings (módulo 2 do material). Todos rodam localmente, sem custo de API.

```bash
uv run python playground.py              # experimentos 1 a 6; salva figuras em outputs/ e docs/assets/img/
uv run python playground.py --compare    # + comparação com modelos maiores (~2,5 GB de download)
```

O arquivo usa células `# %%`: abra no VS Code ou no PyCharm e rode célula a célula. Para gerar um notebook:

```bash
uv run --group dev jupytext --to notebook playground.py
```

- `data.py`: frases por tema, pares (pergunta, passagem) e distratores. Edite à vontade.
- `playground.py`: os experimentos.

Os enunciados dos desafios estão em `docs/labs.md`.
