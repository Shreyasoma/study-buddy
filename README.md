# Study Buddy

A document Q&A app built with retrieval-augmented generation (RAG).
Upload PDFs or text notes, ask questions in plain language, and get
answers based only on your documents, with the source passages shown.

**Status:** In progress. Built as a learning project.

## Planned features
- PDF and TXT upload
- Chunking and embedding-based retrieval
- Answers grounded in retrieved passages, with citations
- "Not found" response when the documents don't contain the answer
- A small test set to measure retrieval and answer quality

## Tech stack
Python, Gemini API, Pydantic, NumPy, pypdf, Streamlit

## Run locally
1. Clone the repo and create a virtual environment
2. `pip install google-genai python-dotenv pydantic numpy pypdf streamlit`
3. Copy `.env.example` to `.env` and add your Gemini API key
4. `python rag.py` to run the connection test