"""A busca nas leis como servidor MCP (Model Context Protocol).

Qualquer cliente MCP (Claude Code, Claude Desktop, IDEs, outros agentes) passa a
ter a ferramenta ``buscar_leis`` sem código de integração. Rode com:

    uv run python -m agentic_rag.mcp_server          # transporte stdio

e registre no Claude Code, por exemplo:

    claude mcp add leis -- uv run --directory /caminho/labs/09-rag-agentico python -m agentic_rag.mcp_server
"""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.documents import Document
from mcp.server.mcpserver import MCPServer

from .sources import label


def build_server(search: Callable[[str, int], list[Document]]) -> MCPServer:
    server = MCPServer(
        "leis-brasileiras",
        instructions="Busca no texto da LGPD, do Marco Civil da Internet e da Lei de Acesso à Informação.",
    )

    @server.tool()
    def buscar_leis(consulta: str, k: int = 4) -> str:
        """Devolve os k trechos de lei mais parecidos com a consulta, cada um com sua fonte (lei e artigos)."""
        return "\n\n".join(f"[{label(d)}]\n{d.page_content}" for d in search(consulta, k))

    return server


def main() -> None:
    from .sources import make_law_retriever

    retriever = make_law_retriever()
    store = retriever.vectorstore
    build_server(lambda q, k: store.similarity_search(q, k=k)).run("stdio")


if __name__ == "__main__":
    main()
