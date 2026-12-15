"""Streamlit frontend: multiple PDF upload, Q&A with citations, summary,
document comparison, conversation history and report export."""
import os
import tempfile

import streamlit as st

from src.rag import (
    ConversationHistory, answer, compare_documents, extract_pdf,
    generate_report, summarize,
)

st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("AI Research Assistant – Smart PDF Intelligence")

if "history" not in st.session_state:
    st.session_state.history = ConversationHistory()
if "docs" not in st.session_state:
    st.session_state.docs = {}  # filename -> chunks

files = st.file_uploader("PDF research papers / books upload karein",
                         type="pdf", accept_multiple_files=True)
if files:
    docs = {}
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.getbuffer())
            path = tmp.name
        try:
            docs[f.name] = extract_pdf(path, source_name=f.name)
        finally:
            os.unlink(path)
    st.session_state.docs = docs
    total = sum(len(v) for v in docs.values())
    st.success(f"{len(docs)} PDF(s) loaded, {total} chunks ready")

docs = st.session_state.docs
all_chunks = [c for chunks in docs.values() for c in chunks]

if all_chunks:
    use_llm = st.checkbox(
        "LLM se jawab generate karein (LLM_API_KEY environment variable chahiye)",
        value=False)
    tab_qa, tab_summary, tab_compare, tab_report = st.tabs(
        ["Ask", "Summary", "Compare documents", "Research report"])

    with tab_qa:
        question = st.text_input("Documents se sawal poochein")
        if st.button("Jawab dein") and question:
            text, sources = answer(question, all_chunks, use_llm=use_llm)
            st.session_state.history.add(question, text, sources)
            st.write(text)
            if sources:
                st.caption("Sources: " + ", ".join(sources))
        if st.session_state.history.entries:
            st.subheader("Conversation history")
            st.markdown(st.session_state.history.to_markdown())
            if st.button("History clear karein"):
                st.session_state.history.clear()

    with tab_summary:
        for name, chunks in docs.items():
            st.subheader(name)
            st.write(summarize(chunks))

    with tab_compare:
        names = list(docs)
        if len(names) >= 2:
            a = st.selectbox("Pehla document", names, index=0)
            b = st.selectbox("Doosra document", names, index=1)
            if st.button("Compare karein"):
                result = compare_documents(docs[a], docs[b], a, b)
                st.write("**Common keywords:**", ", ".join(result["common_keywords"]))
                st.write(f"**Sirf {a} mein:**", ", ".join(result["only_in_a"]))
                st.write(f"**Sirf {b} mein:**", ", ".join(result["only_in_b"]))
                st.write(f"**{a} summary:**", result["summary_a"])
                st.write(f"**{b} summary:**", result["summary_b"])
        else:
            st.info("Comparison ke liye kam az kam 2 PDFs upload karein.")

    with tab_report:
        report = generate_report(all_chunks, st.session_state.history)
        st.markdown(report)
        st.download_button("Report download karein (.md)", report,
                           file_name="research-report.md", mime="text/markdown")
        st.download_button("Report download karein (.txt)", report,
                           file_name="research-report.txt", mime="text/plain")
