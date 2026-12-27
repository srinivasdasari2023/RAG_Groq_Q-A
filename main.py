"""Streamlit interface. Run with: streamlit run main.py"""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from rag import answer, build_index, load_pdfs

PAPERS = Path(__file__).parent / "research_papers"

load_dotenv()
st.title("Ask the research papers")

if not os.getenv("GROQ_API_KEY"):
    st.error("Set GROQ_API_KEY in .env (see .env.example).")
    st.stop()


@st.cache_resource(show_spinner="Reading and indexing the papers...")
def get_index():
    return build_index(load_pdfs(PAPERS), HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))


question = st.text_input("Your question")
if question:
    llm = ChatGroq(model=os.getenv("GROQ_MODEL") or "llama-3.1-8b-instant", temperature=0)
    result = answer(question, get_index(), llm)
    st.write(result.text)
    with st.expander("Passages used"):
        for i, doc in enumerate(result.sources, start=1):
            st.markdown(f"**[{i}] {doc.metadata['source']}, page {doc.metadata['page']}**")
            st.text(doc.page_content)
