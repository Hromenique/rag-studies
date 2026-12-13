"""Módulo 0 — custo de entrada por pergunta em função do tamanho do contexto.

Preços de tabela (US$/milhão de tokens) de um modelo de ponta em 2026-12:
entrada US$ 4,00; leitura de cache US$ 0,20. Confira a página de preços
atualizada antes de reutilizar estes números.
"""
import _style
import matplotlib.pyplot as plt
import numpy as np

PRICE_INPUT = 4.00 / 1_000_000
PRICE_CACHE_READ = 0.20 / 1_000_000

_style.apply()
tokens = np.logspace(3, 6, 200)  # 1k .. 1M tokens no prompt

fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(tokens, tokens * PRICE_INPUT, color=_style.SERIES[0], label="Sem cache")
ax.plot(tokens, tokens * PRICE_CACHE_READ, color=_style.SERIES[1], label="Prefixo em cache (leitura)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Tokens de entrada por pergunta (escala log)")
ax.set_ylabel("US$ por pergunta (escala log)")
ax.set_title("Custo de entrada por pergunta cresce linearmente com o contexto")

marks = [(5_000, "RAG típico\n~5k tokens", (10, -38)), (800_000, "Long context\n~800k tokens", (-60, -85))]
for x, label, offset in marks:
    y = x * PRICE_INPUT
    ax.scatter([x], [y], s=60, color=_style.SERIES[0], zorder=3, edgecolor="white", linewidth=2)
    ax.annotate(f"{label}\nUS$ {y:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."),
                (x, y), textcoords="offset points", xytext=offset, color=_style.TEXT, fontsize=10)

ax.legend(loc="upper left")
ax.text(0.99, 0.02, r"Preço de tabela: US\$ 4,00/M entrada; US\$ 0,20/M leitura de cache",
        transform=ax.transAxes, ha="right", fontsize=8.5, color=_style.TEXT_2)
_style.save(fig, "m00-custo-contexto.png")

# 10 mil perguntas/dia — números citados no texto
for x, label, _ in marks:
    print(f"{label.splitlines()[0]}: US$ {x * PRICE_INPUT * 10_000:,.0f}/dia (sem cache)")
