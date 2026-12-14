# Lab 04: chunking lab

Compara sete estratégias de chunking no golden set, com o mesmo modelo de embedding e busca exata: fixo (500 e 1200), recursivo, semântico, por artigo, artigo + cabeçalho de contexto e parent-child. A teoria e a discussão dos resultados estão no módulo 4.

```bash
uv run python run.py                                     # todas (~2 min em CPU); gera docs/assets/img/m04-chunking.png
uv run python run.py --only por-artigo,artigo+contexto   # só algumas
uv run --group dev pytest
```

Os resultados vão para `outputs/results.json`. A coluna **artigos/chunk** existe para lembrar que chunks que cobrem vários artigos "acertam" mais por construção.
