# 🧠 Multi-Source RAG Research Assistant

A **Retrieval-Augmented Generation (RAG) system** that answers user questions using **semantically retrieved information from multiple document sources** including PDFs, web pages, and raw text.

The system retrieves the most relevant document chunks using **vector similarity search**, generates **document-grounded answers with LLMs**, and produces **concise evidence summaries** to improve interpretability.

This project demonstrates **real-world AI system design**, combining **retrieval pipelines, transformer models, and modular AI architecture**.

---

# 🚀 Features

- 📄 **Multi-Source Document Ingestion**
  - Supports PDFs, web pages, and raw text.

- 🔎 **Semantic Document Retrieval**
  - Uses transformer embeddings and **FAISS vector search** to retrieve relevant context.

- 🧠 **Document-Grounded Question Answering**
  - LLM responses are generated strictly from retrieved documents to reduce hallucinations.

- ✂️ **Answer-Conditioned Summarization**
  - Generates concise summaries aligned with the retrieved evidence.

- 🧩 **Modular AI Pipeline**
  - Separate components for ingestion, retrieval, generation, and summarization.

---

---

# 🛠️ Tech Stack

## Language
- Python 3.9+

## LLMs & NLP
- Hugging Face Transformers
- FLAN-T5 (Question Answering)
- BART (Summarization)

## Retrieval & Embeddings
- Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS (Vector Similarity Search)

## Frameworks & Tools
- LangChain
- Streamlit
- PyTorch

---

<img width="1300" height="500" src="outputs/prediction_1.png">
---
