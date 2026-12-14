"""Testes do lab 03 sem rede: splitter, anotação de artigos, limpeza de PDF e a cadeia LCEL."""
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from rag_langchain.chain import build_rag_chain, format_docs, source_label
from rag_langchain.indexing import split_documents
from rag_langchain.loaders import clean_pdf_text

LAW = (
    "CAPÍTULO I\n\nArt. 1º Esta Lei trata de dados.\n\n"
    "Art. 2º O titular tem direito a obter:\n\nI - acesso aos dados;\n\nII - correção de dados;\n\n"
    "III - eliminação dos dados.\n\nArt. 3º Esta Lei entra em vigor na data de sua publicação."
)


def make_doc(**meta):
    return Document(page_content=LAW, metadata={"doc_id": "lt", "short_title": "LT", **meta})


def test_chunks_inherit_article_from_start_index():
    chunks = split_documents([make_doc()], chunk_size=60, chunk_overlap=0)
    inciso = next(c for c in chunks if "eliminação" in c.page_content)
    # o chunk não contém "Art. 2º", mas começa dentro dele
    assert "2" in inciso.metadata["article_ids"].split(",")
    assert all(c.id.startswith("lt#") for c in chunks)


def test_page_is_computed_from_offsets():
    doc = make_doc(page_starts=[0, LAW.index("Art. 3º")])
    chunks = split_documents([doc], chunk_size=60, chunk_overlap=0)
    assert chunks[0].metadata["page"] == 1 and chunks[-1].metadata["page"] == 2
    assert all("page_starts" not in c.metadata for c in chunks)  # Chroma não aceita listas


def test_clean_pdf_text_joins_broken_lines_and_keeps_structure():
    raw = "Art. 4º Esta Lei não se aplica ao\ntratamento de dados  pessoais:\nI - realizado por pessoa\nnatural;\n§ 1º O tratamento"
    cleaned = clean_pdf_text(raw)
    assert "ao tratamento de dados pessoais:" in cleaned
    assert "\n\nI - realizado por pessoa natural;" in cleaned
    assert "\n\n§ 1º" in cleaned


def test_clean_pdf_text_removes_editorial_notes():
    raw = "I - acesso aos dados; (Inciso com redação dada pela Lei nº 13.853, de\n8/7/2019)\nII - correção"
    cleaned = clean_pdf_text(raw)
    assert "redação dada" not in cleaned and "acesso aos dados;" in cleaned and "\n\nII - correção" in cleaned


def test_format_docs_numbers_and_escapes():
    docs = [Document(page_content="a < b", metadata={"short_title": "LT", "articles": "Art. 1º"})]
    out = format_docs(docs)
    assert '<documento id="1" fonte="LT, Art. 1º">' in out and "a &lt; b" in out
    assert source_label(Document(page_content="", metadata={"short_title": "LT", "page": 3})) == "LT (p. 3)"


def test_rag_chain_with_fake_retriever_and_model():
    docs = [Document(page_content="O titular pode revogar o consentimento.", metadata={"short_title": "LT"})]
    retriever = RunnableLambda(lambda question: docs)
    llm = FakeListChatModel(responses=["Pode revogar [1]."])
    result = build_rag_chain(retriever, llm).invoke("posso revogar?")
    assert result["question"] == "posso revogar?"
    assert result["docs"] == docs
    assert result["answer"] == "Pode revogar [1]."
