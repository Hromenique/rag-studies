"""Módulo 2 — concentração de medida: cossenos entre vetores aleatórios por dimensão."""
import _style
import matplotlib.pyplot as plt
import numpy as np

_style.apply()
rng = np.random.default_rng(42)
fig, ax = plt.subplots(figsize=(8, 4.2))
bins = np.linspace(-1, 1, 161)
for color, d in zip(_style.SERIES, [2, 16, 128, 768]):
    a = rng.standard_normal((20_000, d))
    b = rng.standard_normal((20_000, d))
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    ax.hist(cos, bins=bins, density=True, histtype="step", linewidth=2, color=color,
            label=f"d = {d}  (desvio-padrão {cos.std():.3f})".replace(".", ","))
ax.set_xlabel("Similaridade de cosseno entre dois vetores aleatórios (20 mil pares gaussianos por dimensão)")
ax.set_ylabel("Densidade")
ax.set_title("Em alta dimensão, vetores aleatórios são quase ortogonais")
ax.legend(loc="upper left")
_style.save(fig, "m02-concentracao.png")
