# Study Buddy

A document Q&A app using retrieval-augmented generation (RAG). Upload PDF or
text notes, ask questions, and get answers based only on your documents, with
the source passages shown. If the documents don't contain the answer, it says so.

## Live demo
**Try it here: https://study-buddy-j3qzjuizzjhevejjmuqtze.streamlit.app/**

Upload a small PDF or TXT file and ask a question, or test with your own notes.
The app runs on a free tier, so it may take a few seconds to wake up if it has
been idle, and indexing is slow for larger files. Please don't upload sensitive
documents: text is sent to Google's Gemini API for processing.

## How it works
1. Extract text from the uploaded file and split it into overlapping chunks (~200 words)
2. Embed each chunk with Gemini (`gemini-embedding-001`)
3. Embed the question and find the closest chunks by cosine similarity
4. Send only those chunks to Gemini with strict rules: answer only from the sources, cite them
5. Validate the model's structured (JSON) output, then show the answer and sources

"Not found" is handled in layers: a similarity threshold, a `found` flag from
the model, and a check that every citation points to a real retrieved chunk.

## Tech stack
Python, Gemini API, Pydantic, NumPy, pypdf, Streamlit

## Run locally
    git clone https://github.com/Shreyasoma/study-buddy
    cd study-buddy
    python -m venv venv && venv\Scripts\activate
    pip install -r requirements.txt
    copy .env.example .env     (then add your Gemini API key)
    streamlit run app.py

## Limitations
- PDF and TXT only; scanned PDFs (images) are not supported
- Tables and images in documents are ignored
- In-memory vector search, no vector database; suited to small documents
- Free-tier rate limits make indexing slow (about 1 minute per 80 chunks)
- Each question is answered independently, with no chat history
