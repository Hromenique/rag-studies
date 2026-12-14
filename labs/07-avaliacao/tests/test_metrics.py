import math

from rag_eval.metrics import (
    citation_precision,
    hit_at_k,
    is_refusal,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
)
from run import corrupt_numbers


def test_ranking_metrics():
    rel = [False, True, False, True, False]
    assert hit_at_k(rel, 1) == 0 and hit_at_k(rel, 5) == 1
    assert reciprocal_rank(rel, 5) == 0.5
    assert precision_at_k(rel, 5) == 0.4
    assert math.isclose(ndcg_at_k([True, False], 2), 1.0)
    # relevante na posição 2 de 2 possíveis: DCG = 1/log2(3); ideal = 1
    assert math.isclose(ndcg_at_k([False, True], 2, n_relevant=1), 1 / math.log2(3))


def test_refusal_detection():
    assert is_refusal("Não encontrei a informação nos documentos fornecidos.")
    assert is_refusal("Os documentos não tratam de trânsito.")
    assert not is_refusal("O prazo é de 15 dias [2].")


def test_citation_precision():
    assert citation_precision([], {1: True}) is None
    assert citation_precision([1, 3], {1: True, 3: False}) == 0.5


def test_corrupt_numbers():
    assert corrupt_numbers("prazo de 15 dias (LGPD, art. 19)") == "prazo de 31 dias (LGPD, art. 19)"
    assert corrupt_numbers("nos termos do art. 18 e do § 5º, em 20 dias") == "nos termos do art. 18 e do § 5º, em 41 dias"
    assert "50.000.000" not in corrupt_numbers("limitada a R$ 50.000.000,00")
    assert corrupt_numbers("veja o art. 18 da Lei nº 13.709") is None
