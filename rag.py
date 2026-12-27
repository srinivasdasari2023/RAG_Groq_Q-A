"""Question answering over a folder of PDFs. No user interface code, so it can be tested alone."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     ("Answer using only the numbered passages. Cite them like [1]. If the passages do not "
     "contain the answer, say that you could not find it.\n\n{context}")),
    ("human", "{question}"),
])


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Document]


def load_pdfs(folder: Path) -> list[Document]:
    """One document per page that has text, tagged with its file name and page number."""
    pages = []
    for path in sorted(folder.glob("*.pdf")):
        for number, page in enumerate(PdfReader(path).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Document(text, metadata={"source": path.name, "page": number}))
    if not pages:
        raise ValueError(f"No readable PDF text found in {folder}")
    return pages


def build_index(pages: list[Document], embeddings: Embeddings) -> InMemoryVectorStore:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return InMemoryVectorStore.from_documents(splitter.split_documents(pages), embeddings)


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] {d.metadata['source']}, page {d.metadata['page']}\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


def answer(question: str, index: InMemoryVectorStore, llm: BaseChatModel, k: int = 4) -> Answer:
    docs = index.similarity_search(question, k=k)
    text = (PROMPT | llm | StrOutputParser()).invoke(
        {"context": format_context(docs), "question": question})
    return Answer(text, docs)
