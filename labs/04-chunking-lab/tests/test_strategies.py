import numpy as np
from chunking_lab.strategies import (
    Law,
    articles_in_span,
    by_article,
    fixed_size,
    parent_child,
    parse_articles,
    semantic,
)

TEXT = (
    "CAPÍTULO I\n\nDISPOSIÇÕES GERAIS\n\nArt. 1º Esta Lei trata de dados.\n\n"
    "CAPÍTULO II\n\nDOS DIREITOS\n\nSeção I\n\nDo Acesso\n\n"
    "Art. 2º O titular tem direito a obter:\n\nI - acesso aos dados;\n\nII - eliminação dos dados.\n\n"
    "Art. 3º-A. Esta Lei entra em vigor na data de sua publicação."
)
LAW = Law("lt", "LT", TEXT)


def test_parse_articles_tracks_hierarchy():
    units = parse_articles(LAW)
    assert [u.article_id for u in units] == ["1", "2", "3-A"]
    assert units[1].path == "LT › CAPÍTULO II — DOS DIREITOS › Seção I — Do Acesso › Art. 2"
    assert units[1].caput == "Art. 2º O titular tem direito a obter:"
    assert "eliminação" in units[1].text


def test_first_sentence_skips_article_number_with_period():
    from chunking_lab.strategies import first_sentence
    assert first_sentence("Art. 18. O titular tem direito, nos termos do art. 4º desta Lei: I - x") == \
        "Art. 18. O titular tem direito, nos termos do art. 4º desta Lei:"


def test_articles_in_span_includes_article_in_force_at_start():
    start = TEXT.index("II - eliminação")
    assert articles_in_span(TEXT, start, start + 20) == ["2"]
    assert articles_in_span(TEXT, 0, len(TEXT)) == ["1", "2", "3-A"]


def test_fixed_size_overlap():
    chunks = fixed_size(LAW, 100, 20)
    assert chunks[0].embed_text[-20:] == chunks[1].embed_text[:20]


def test_context_header_on_continuation_chunks():
    plain = by_article(LAW, 60, with_context=False)
    ctx = by_article(LAW, 60, with_context=True)
    cont = next(c for c in ctx if "eliminação" in c.embed_text)
    assert "(continuação) — Art. 2º O titular tem direito a obter:" in cont.embed_text
    assert len(plain) == len(ctx)


def test_parent_child_children_point_to_full_parent():
    chunks = parent_child(LAW, child_chars=40, parent_max_chars=2000)
    art2 = [c for c in chunks if c.article_ids == ["2"]]
    assert len(art2) > 1 and len({c.parent_id for c in art2}) == 1
    assert all("eliminação" in c.llm_text for c in art2)  # o LLM recebe o artigo inteiro


def test_semantic_cuts_at_largest_jump():
    def fake_embed(texts):  # artigos 1 e 3 "parecidos", 2 diferente
        return np.array([[1.0, 0.0] if "Art. 2" not in t and not t.startswith(("I -", "II -")) else [0.0, 1.0] for t in texts])
    chunks = semantic(LAW, fake_embed, percentile=50, max_chars=10_000)
    assert len(chunks) >= 2
