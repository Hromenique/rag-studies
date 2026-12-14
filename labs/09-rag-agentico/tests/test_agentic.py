import anyio
from agentic_rag.decisions import AnswerCheck, Grade, Grades, LawRoute, SearchQuery
from agentic_rag.graph import Config, build_graph
from agentic_rag.mcp_server import build_server
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

LAW = [Document("Art. 18 O titular tem direito...", metadata={"short_title": "LGPD", "articles": "Art. 18"}),
       Document("Art. 9º neutralidade...", metadata={"short_title": "Marco Civil da Internet", "articles": "Art. 9"})]
WEB = [Document("A Lei 12.737/2012 tipifica a invasão...", metadata={"origin": "web", "title": "Lei Carolina Dieckmann"})]


def scripted(**answers):
    """decide() falso: devolve, por schema, as respostas na ordem dada."""
    queues = {k: list(v) for k, v in answers.items()}
    calls = []

    def decide(prompt, schema):
        calls.append(schema.__name__)
        return queues[schema.__name__].pop(0)

    decide.calls = calls
    return decide


def run(decide, responses, config=None):
    web_queries = []

    def web(q):
        web_queries.append(q)
        return WEB

    graph = build_graph(RunnableLambda(lambda q: LAW), web, FakeListChatModel(responses=responses), decide,
                        config or Config())
    return graph.invoke({"question": "pergunta"}), web_queries


def test_caminho_feliz_nas_leis():
    decide = scripted(LawRoute=[LawRoute(tema="direitos", lei="LGPD")],
                      Grades=[Grades(avaliacoes=[Grade(trecho=1, relevante=True), Grade(trecho=2, relevante=False)])],
                      AnswerCheck=[AnswerCheck(sustentada=True, responde=True)])
    out, web = run(decide, ["Resposta [1]."])
    assert out["route"] == "leis" and out["grades"] == [True, False]
    assert [d.metadata["articles"] for d in out["docs"]] == ["Art. 18"]  # o irrelevante saiu
    assert out["answer"] == "Resposta [1]." and out["llm_calls"] == 4 and web == []


def test_rota_web():
    decide = scripted(LawRoute=[LawRoute(tema="crime", lei="nenhuma")],
                      SearchQuery=[SearchQuery(consulta="invasão de computador pena")],
                      AnswerCheck=[AnswerCheck(sustentada=True, responde=True)])
    out, web = run(decide, ["Pena de detenção [1]."])
    assert web == ["invasão de computador pena"] and out["used_web"]
    assert "retrieved" not in out  # nem chegou a buscar nas leis


def test_nenhum_trecho_relevante_vai_para_a_web():
    decide = scripted(LawRoute=[LawRoute(tema="?", lei="LAI")],
                      Grades=[Grades(avaliacoes=[Grade(trecho=1, relevante=False), Grade(trecho=2, relevante=False)])],
                      SearchQuery=[SearchQuery(consulta="x")],
                      AnswerCheck=[AnswerCheck(sustentada=True, responde=True)])
    out, web = run(decide, ["R."])
    assert web == ["x"] and out["docs"] == WEB


def test_checagem_manda_para_a_web_e_depois_regenera():
    decide = scripted(LawRoute=[LawRoute(tema="", lei="LGPD")],
                      Grades=[Grades(avaliacoes=[Grade(trecho=1, relevante=True)])],
                      SearchQuery=[SearchQuery(consulta="y")],
                      AnswerCheck=[AnswerCheck(sustentada=True, responde=False),  # leis não bastaram
                                   AnswerCheck(sustentada=False, responde=True),  # inventou algo
                                   AnswerCheck(sustentada=True, responde=True)])
    out, web = run(decide, ["Não encontrei.", "Resposta com invenção.", "Resposta fiel [1]."])
    assert web == ["y"] and out["generations"] == 2 and out["llm_calls"] == 9 and out["answer"] == "Resposta fiel [1]."
    assert decide.calls == ["LawRoute", "Grades", "AnswerCheck", "SearchQuery", "AnswerCheck", "AnswerCheck"]


def test_desligando_tudo_sobra_o_rag_ingenuo():
    decide = scripted()
    out, _ = run(decide, ["R [1]."], Config(route=False, grade=False, check=False))
    assert out["llm_calls"] == 1 and decide.calls == [] and len(out["docs"]) == 2


def test_servidor_mcp():
    from mcp import Client

    server = build_server(lambda q, k: LAW[:k])

    async def main():
        async with Client(server) as client:
            tools = await client.list_tools()
            result = await client.call_tool("buscar_leis", {"consulta": "direitos", "k": 1})
            return [t.name for t in tools.tools], result.content[0].text

    names, text = anyio.run(main)
    assert names == ["buscar_leis"]
    assert text.startswith("[LGPD, Art. 18]") and "neutralidade" not in text
