# streamlit_app.py
import streamlit as st
from ingestion.pdf_loader import load_pdfs
from ingestion.url_loader import load_urls
from ingestion.text_loader import load_text
from vectorstore.vectorstore_utils import build_vectorstore
from agents.retriever_agent import RetrieverAgent
from agents.qa_agent import QAAgent
from agents.summarizer_agent import SummarizerAgent
import os

st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("🧠 AI Research Assistant")

# --- Sidebar for Inputs ---
st.sidebar.header("📥 Document Inputs")

uploaded_files = st.sidebar.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
urls_input = st.sidebar.text_area("Enter URLs (one per line)")
raw_text_input = st.sidebar.text_area("Or enter raw text here")

if st.sidebar.button("Load Documents"):
    all_docs = []

    # Load PDFs
    if uploaded_files:
        pdf_folder = "temp_pdfs"
        os.makedirs(pdf_folder, exist_ok=True)
        for file in uploaded_files:
            with open(os.path.join(pdf_folder, file.name), "wb") as f:
                f.write(file.getbuffer())
        pdf_docs = load_pdfs(pdf_folder)
        all_docs.extend(pdf_docs)
        st.sidebar.success(f"Loaded {len(pdf_docs)} PDF chunks!")

    # Load URLs
    if urls_input.strip():
        urls = [url.strip() for url in urls_input.split("\n") if url.strip()]
        url_docs = load_urls(urls)
        all_docs.extend(url_docs)
        st.sidebar.success(f"Loaded {len(url_docs)} URL chunks!")

    # Load raw text
    if raw_text_input.strip():
        text_docs = load_text(raw_text_input)
        all_docs.extend(text_docs)
        st.sidebar.success(f"Loaded {len(text_docs)} text chunks!")

    if not all_docs:
        st.sidebar.warning("No documents loaded! Please upload files, URLs, or enter text.")
    else:
        st.session_state["vectorstore"] = build_vectorstore(all_docs)
        st.sidebar.success("✅ Vectorstore built successfully!")

# --- User Query ---
st.header("💬 Ask a Question")
query = st.text_input("Enter your question here:")

if st.button("Get Answer") and query:
    if "vectorstore" not in st.session_state:
        st.warning("Please load documents first!")
    else:
        # Initialize Agents
        retriever = RetrieverAgent(st.session_state["vectorstore"])
        qa_agent = QAAgent()
        summarizer = SummarizerAgent()

        with st.spinner("🔍 Retrieving context..."):
            context = retriever.retrieve(query)

        with st.spinner("📝 Generating answer..."):
            answer = qa_agent.answer(query, context)

        with st.spinner("📰 Summarizing context..."):
            summary_input = f"""
            Question:
            {query}
            Answer:
            {answer}
            Supporting Context:
            {context}
            """
            context_summary = summarizer.summarize(summary_input)

        # --- Display Results ---
        st.subheader("Answer")
        st.write(answer)

        st.subheader("Supporting Evidence (Summary)")
        st.write(context_summary)

        st.subheader("Full Retrieved Documents")
        with st.expander("Show/Hide"):
            st.write(context)
