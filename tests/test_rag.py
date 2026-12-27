from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import FakeListChatModel

from rag import answer, build_index, format_context, load_pdfs

PAPERS = Path(__file__).parent.parent / "research_papers"


class KeywordEmbedding(Embeddings):
    """Counts a few words, so similarity is predictable without downloading a model."""
    words = ("rain", "attention", "price")

    def embed_query(self, text):
        return [text.lower().count(w) + 0.01 for w in self.words]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def page(text, source="a.pdf", number=1):
    return Document(text, metadata={"source": source, "page": number})


def test_bundled_papers_load_with_page_numbers():
    pages = load_pdfs(PAPERS)
    assert {p.metadata["source"] for p in pages} == {"Attention.pdf", "LLM.pdf"}
    assert pages[0].metadata["page"] == 1


def test_empty_folder_is_reported(tmp_path):
    with pytest.raises(ValueError, match="No readable PDF"):
        load_pdfs(tmp_path)


def test_long_pages_are_split():
    index = build_index([page("word " * 1000)], DeterministicFakeEmbedding(size=8))
    assert len(index.store) > 1


def test_answer_returns_the_most_relevant_passage():
    index = build_index([page("rain rain"), page("attention heads", "b.pdf", 7)], KeywordEmbedding())
    result = answer("what is attention?", index, FakeListChatModel(responses=["It is X [1]"]), k=1)
    assert result.text == "It is X [1]"
    assert result.sources[0].metadata == {"source": "b.pdf", "page": 7}


def test_context_is_numbered_for_citations():
    assert format_context([page("x"), page("y", "b.pdf", 2)]) == "[1] a.pdf, page 1\nx\n\n[2] b.pdf, page 2\ny"
