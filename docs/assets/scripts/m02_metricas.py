"""Módulo 2 — geometria das métricas de similaridade em 2D."""
import _style
import matplotlib.pyplot as plt
import numpy as np

_style.apply()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6))

def arrow(ax, v, color, label, offset=(0.05, 0.05)):
    ax.annotate("", xy=v, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=14))
    ax.text(v[0] + offset[0], v[1] + offset[1], label, color=_style.TEXT, fontsize=11, fontweight="bold")

# Painel 1: cosseno ignora magnitude
a = np.array([1.0, 0.5]); c = 2.2 * a; b = np.array([0.4, 1.3])
arrow(ax1, a, _style.SERIES[0], "a", offset=(-0.05, 0.12))
arrow(ax1, c, _style.SERIES[0], "c = 2,2·a")
arrow(ax1, b, _style.SERIES[1], "b")
cos = lambda x, y: x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
ax1.text(0.02, 0.97,
         f"cos(a, c) = {cos(a, c):.2f}   |a − c| = {np.linalg.norm(a - c):.2f}\n"
         f"cos(a, b) = {cos(a, b):.2f}   |a − b| = {np.linalg.norm(a - b):.2f}",
         transform=ax1.transAxes, va="top", fontsize=9.5, color=_style.TEXT_2, family="monospace")
ax1.text(0.02, 0.80, "Pelo cosseno, c é o mais similar a a;\npela distância L2, b é mais próximo.",
         transform=ax1.transAxes, va="top", fontsize=9.5, color=_style.TEXT)
ax1.set_title("Sem normalização, métricas discordam")

# Painel 2: vetores normalizados no círculo unitário
t = np.linspace(0, 2 * np.pi, 300)
ax2.plot(np.cos(t), np.sin(t), color=_style.GRID, lw=1.5)
for v, name, color in [(a, "â", _style.SERIES[0]), (b, "b̂", _style.SERIES[1])]:
    arrow(ax2, v / np.linalg.norm(v), color, name)
ah, bh = a / np.linalg.norm(a), b / np.linalg.norm(b)
ax2.text(0.02, 0.03,
         f"â·b̂ = cos = {ah @ bh:.2f}\n|â − b̂|² = {np.linalg.norm(ah - bh) ** 2:.2f} = 2 − 2·cos",
         transform=ax2.transAxes, va="bottom", fontsize=9.5, color=_style.TEXT_2, family="monospace")
ax2.set_title("Normalizados: dot = cosseno, L2 equivalente")

for ax, lim in [(ax1, (-0.3, 2.6)), (ax2, (-1.2, 1.4))]:
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.axhline(0, color=_style.NEUTRAL, lw=0.8); ax.axvline(0, color=_style.NEUTRAL, lw=0.8)
fig.tight_layout()
_style.save(fig, "m02-metricas.png")
