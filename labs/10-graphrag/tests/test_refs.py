from graph_rag.refs import _expand, article_structure, build_graph, find_references, split_articles

LAW = """\
CAPÍTULO I

DISPOSIÇÕES PRELIMINARES

Art. 1º Esta Lei dispõe sobre dados.

Art. 2º Aplica-se o art. 1º desta Lei, salvo o disposto no art. 5º da Lei nº 9.507, de 1997.

CAPÍTULO II

DO TRATAMENTO

Seção I

Dos Requisitos

Art. 3º Nos termos dos arts. 1º e 2º, e dos arts. 4 a 5-A.

Art. 4º Ver § 1º deste artigo e o art. 3º.

Art. 5-A Texto.
"""


def test_expand():
    assert _expand("7º e 11") == ["7", "11"]
    assert _expand("52 a 54") == ["52", "53", "54"]
    assert _expand("55-J") == ["55-J"]


def test_referencias_internas_e_externas():
    internal, external = find_references("Art. 9º Conforme o art. 7º desta Lei e o art. 1º da Lei nº 12.527, de 2011.")
    assert internal == ["7"]
    assert external and external[0].startswith("art. 1º da Lei nº 12.527")


def test_cabecalho_nao_e_remissao():
    assert find_references("Art. 18. O titular tem direitos.") == ([], [])


def test_artigos_e_estrutura():
    arts = split_articles(LAW)
    assert list(arts) == ["1", "2", "3", "4", "5-A"]
    st = article_structure(LAW)
    assert st["1"] == ("Capítulo I — DISPOSIÇÕES PRELIMINARES", "")
    assert st["3"] == ("Capítulo II — DO TRATAMENTO", "Seção I — Dos Requisitos")


def test_grafo():
    lg = build_graph({"lei": LAW})
    g = lg.graph
    assert set(g.successors("lei:3")) == {"lei:1", "lei:2", "lei:4", "lei:5-A"}  # "4 a 5-A" não expande letra
    assert set(g.successors("lei:2")) == {"lei:1"}  # a remissão à Lei 9.507 não vira aresta
    assert lg.external["lei:2"]
    assert set(lg.neighbors("lei:4")) == {"lei:3"}
    assert lg.siblings("lei:3") == ["lei:4", "lei:5-A"]
