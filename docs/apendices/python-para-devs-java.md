# Python para devs Java/JS

Este é o mínimo de Python para ler e modificar os labs com confiança, comparado com o que você já conhece.

## Ferramentas

| Conceito | Java | JS/TS | Python (neste repo) |
|---|---|---|---|
| Gerenciador de dependências | Maven/Gradle | npm/pnpm | **uv** |
| Arquivo do projeto | `pom.xml` | `package.json` | `pyproject.toml` |
| Lockfile | — / `gradle.lockfile` | `package-lock.json` | `uv.lock` |
| Isolamento de dependências | classpath por projeto | `node_modules/` | ambiente virtual `.venv/` |
| Monorepo | multi-module | workspaces | **uv workspace** (`[tool.uv.workspace]`) |
| Rodar algo no ambiente | `mvn exec:java` | `npx` / `npm run` | `uv run <comando>` |
| Testes | JUnit | Jest/Vitest | **pytest** |
| Lint/format | Checkstyle/Spotless | ESLint/Prettier | **ruff** |
| Notebook/REPL | jshell | node REPL | Jupyter / células `# %%` |

## Sintaxe em 30 segundos

```python
from dataclasses import dataclass, field     # import seletivo, como em TS

@dataclass                                   # ≈ record do Java / interface + construtor
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)   # default mutável precisa de factory

    @property                                # getter: chunk.source (sem parênteses)
    def source(self) -> str:
        return self.metadata.get("title", self.chunk_id)

chunks = [Chunk(str(i), t) for i, t in enumerate(textos)]   # list comprehension ≈ stream().map()
longos = [c for c in chunks if len(c.text) > 500]           # ≈ filter()
por_id = {c.chunk_id: c for c in chunks}                     # dict comprehension ≈ Collectors.toMap
primeiro = next((c for c in chunks if "LGPD" in c.text), None)   # ≈ findFirst().orElse(null)

def buscar(query: str, k: int = 5, *, filtro: str | None = None) -> list[Chunk]:
    ...   # k tem default; filtro é keyword-only (depois do *): buscar("x", filtro="lgpd")
```

| Java/TS | Python |
|---|---|
| `interface Embedder { ... }` | `class Embedder(Protocol): ...` (tipagem estrutural, como em TS) |
| `null` / `undefined` | `None` |
| `x != null ? x : y` | `x if x is not None else y` (ou `x or y` quando falsy basta) |
| `String.format` / template literal | f-string: `f"{nome}: {score:.3f}"` |
| `try/catch/finally` | `try/except/finally` |
| `try (var r = ...)` / `using` | `with open(...) as f:` |
| `List<Float>` de vetores | `numpy.ndarray` com `shape` e `dtype` |
| `Optional<T>` | `T \| None` |
| `static void main` | `if __name__ == "__main__": main()` |

## NumPy em 5 operações (tudo que os labs usam)

```python
import numpy as np

M = np.random.rand(1000, 384).astype(np.float32)  # matriz: 1000 vetores de 384 dims
q = np.random.rand(384).astype(np.float32)        # um vetor

M.shape                    # (1000, 384)
scores = M @ q             # multiplicação matriz × vetor → (1000,)  (o "@" é o matmul)
norms = np.linalg.norm(M, axis=1)   # norma de cada linha → (1000,)
M_norm = M / norms[:, None]          # broadcasting: divide cada linha pela sua norma
top5 = np.argsort(-scores)[:5]       # índices dos 5 maiores scores
```

!!! tip "Tipagem"
    As anotações de tipo (`def f(x: int) -> str`) **não são verificadas em tempo de execução**. Servem para a IDE e para verificadores estáticos como `mypy` e `pyright`. Pense nelas como o TypeScript do Python.

## Leituras

- [Documentação do uv](https://docs.astral.sh/uv/)
- [Python Tutorial oficial](https://docs.python.org/3/tutorial/) (capítulos 3 a 9)
- [NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)
