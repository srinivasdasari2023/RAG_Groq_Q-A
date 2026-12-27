# PDF question answering with citations

Ask questions about a folder of research papers and see the exact passages behind each answer.

**Problem:** long papers are slow to search, and an unsupported AI answer is hard to trust. This app
answers only from the retrieved passages and shows their file and page number.

```mermaid
flowchart LR
  P[PDF folder] --> S[Split by page, then 1,000-character chunks] --> E[MiniLM embeddings] --> V[(In-memory index)]
  Q[Question] --> V --> C[Top 4 passages] --> L[Groq LLM] --> A[Answer with citations]
```

## Run it

Needs Python 3.12 and a [Groq API key](https://console.groq.com/keys).

```bash
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY
streamlit run main.py
```

The first question downloads the embedding model and indexes the papers. Put your own PDFs in
`research_papers/` to use them instead.

## Code

| File | Role |
|---|---|
| `rag.py` | Loading, chunking, retrieval and answering |
| `main.py` | Streamlit interface |
| `tests/` | Tests with fake models; no API key or network needed |

Run the checks with `pip install -r requirements-dev.txt`, then `ruff check .` and `pytest`.

## Limits

- The index is held in memory and rebuilt when the app restarts.
- Scanned PDFs without a text layer are not supported.
- Answer quality has not been measured; the tests cover the pipeline, not the model.

## Background

Started in 2024 as a LangChain learning exercise and rewritten in December 2026 with separate
logic, page citations, pinned dependencies and tests.
