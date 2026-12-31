"""Streamlit demo: ask a question about the Flask docs. Answers must carry a quote that code verifies."""
import os, sys
from pathlib import Path
import streamlit as st
sys.path.insert(0, str(Path(__file__).parent / "src"))
from corpus import load_chunks
from retrieval import Retriever
from answer import answer_question

st.set_page_config(page_title="Verified-Citation RAG", page_icon="🔎", layout="centered")

@st.cache_resource
def get_retriever():
    return Retriever(load_chunks(Path(__file__).parent / "data" / "flask_docs"))

R = get_retriever()
st.title("Verified-Citation RAG")
st.caption("Ask about the Flask docs. The model must quote the docs, and plain code checks the quote is really there. "
           "No verified quote means no answer.")

def _secret():
    try:
        return os.environ.get("GROQ_API_KEY") or st.secrets["GROQ_API_KEY"]
    except Exception:
        return None
key = _secret()
with st.sidebar:
    mode = st.selectbox("Search mode", ["hybrid_rerank", "hybrid", "bm25", "dense"], help="dense = TF-IDF + SVD (offline), not neural")
    k = st.slider("Passages given to the model", 2, 8, 4)
    typed = st.text_input("Groq API key (optional)", type="password", help="Used only in this session. Without a key the app shows search results only.")
key = typed or key
q = st.text_input("Your question", placeholder="Can I run uWSGI on Windows?")
R_mode = mode
if q:
    if not key:
        st.info("Search-only mode (no API key). Top passages:")
        for i, sc in R.search(q, k=k, mode=R_mode):
            c = R.chunks[i]
            with st.expander(f"{c.doc}  ·  {c.title}  ·  score {sc:.3f}"):
                st.write(c.text)
    else:
        from llm import make_llm
        llm = make_llm(key)
        with st.spinner("Searching and asking the model..."):
            res, src = answer_question(q, R, llm, k=k, mode=R_mode)
        if res.status == "ANSWERED":
            st.success(res.answer)
            for v in res.verified:
                st.markdown(f"**Verified quote** from `{src[v['chunk']]}`:")
                st.code(v["quote"], language=None)
            if res.rejected:
                st.warning(f"{len(res.rejected)} quote(s) rejected because they were not found in the docs.")
            for w in res.warnings:
                st.caption("⚠ " + w)
        elif res.status == "REFUSED_MODEL":
            st.info("The docs passages I found do not answer this question, so I will not guess.")
        elif res.status == "REFUSED_UNVERIFIED":
            st.error("The model tried to answer but its quote could not be found in the docs, so the answer was blocked.")
            for r in res.rejected:
                st.code(r["quote"], language=None)
        else:
            st.error("The model reply could not be read. Please try again.")
