import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
from app.main import build_index, run_query_pipeline

st.set_page_config(
    page_title="Agentic RAG Demo",
    page_icon="🤖",
    layout="wide"
)

st.title("Agentic RAG PDF Q&A Demo")
st.markdown("Ask questions based on your PDF knowledge base. Citations and retrieval traces are shown.")

with st.sidebar:
    st.header("Index Options")
    if st.button("Rebuild Index"):
        with st.spinner("Building index..."):
            build_index()
        st.success("Index successfully rebuilt!")
        st.session_state["query_input"] = ""  # <--- reset

st.header("Ask a Question")
query = st.text_input("Enter your question here:", key="query_input")

if query:
    with st.spinner("Retrieving answer..."):
        result = run_query_pipeline(query)

    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Citations")
    for c in result["citations"]:
        st.write(c)

    st.subheader("Confidence")
    st.write(result["confidence"])

    st.subheader("Retrieval Trace (Top-k Chunks)")
    st.table(result["retrieval_trace"])


