import numpy as np
from advanced_retrieval.fusion import mmr, rrf
from advanced_retrieval.lexical import BM25, fold, tokenize
from advanced_retrieval.query_llm import parse_lines

DOCS = [
    "O titular tem direito à eliminação dos dados pessoais.",
    "A pseudonimização é o tratamento pelo qual um dado perde a associação.",
    "Os dados anonimizados não são considerados dados pessoais.",
    "Art. 55-J. Compete à ANPD zelar pela proteção dos dados pessoais.",
]


def test_fold_and_tokenize():
    assert fold("Pseudonimização") == "pseudonimizacao"
    assert tokenize("Art. 55-J da LGPD: dados pessoais") == ["55-j", "lgpd", "dado", "pessoai"]


def test_bm25_prefers_rare_terms():
    bm25 = BM25(DOCS)
    scores = bm25.scores("pseudonimização de dados")
    assert int(np.argmax(scores)) == 1  # "pseudonimização" é raro: pesa mais que "dados"
    assert bm25.scores("55-J")[3] > 0 and bm25.scores("55-J")[0] == 0


def test_rrf_rewards_agreement():
    # doc 2 é 2º nas duas listas; docs 0 e 1 são 1º em uma só e ausentes na outra
    assert rrf([[0, 2, 3], [1, 2, 4]])[0] == 2


def test_mmr_avoids_duplicates():
    q = np.array([1.0, 0.0])
    cands = np.array([[1.0, 0.0], [0.999, 0.045], [0.8, 0.6]])
    cands = cands / np.linalg.norm(cands, axis=1, keepdims=True)
    assert mmr(q, cands, [10, 11, 12], k=2, lam=1.0) == [10, 11]  # só relevância: pega o duplicado
    assert mmr(q, cands, [10, 11, 12], k=2, lam=0.3) == [10, 12]  # com diversidade: pula o duplicado


def test_parse_lines_strips_numbering():
    text = "1. Primeira pergunta reescrita?\n- Segunda pergunta reescrita?\n\n3) Terceira pergunta reescrita?\nextra"
    assert parse_lines(text) == ["Primeira pergunta reescrita?", "Segunda pergunta reescrita?",
                                 "Terceira pergunta reescrita?"]
