import os
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

# Load variables from the .env file into the environment
load_dotenv() 

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY not found. Check your .env file.")

# Settings in one place, so they're easy to change later
CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"

client = genai.Client()

def ask_llm(prompt):
    """Send a prompt to the chat model and return the text."""
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    return response.text

def embed_texts(texts, task_type):
    """Turn a list of texts into a list of vectors."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [e.values for e in result.embeddings]

def load_text(path):
    """Read a .txt or .pdf file and return its text."""
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        pages = [(page.extract_text() or "") for page in reader.pages]
        text = "\n\n".join(pages)
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    if not text.strip():
        raise ValueError(
            f"No text found in {path}. It may be a scanned PDF (images only)."
        )
    return text


def _split_long(text, max_words):
    """Break text longer than max_words into smaller pieces, by sentence first."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= max_words:
            pieces.append(sentence)
        else:
            # A "sentence" with no punctuation (code, a table...): cut by words
            for i in range(0, len(words), max_words):
                pieces.append(" ".join(words[i:i + max_words]))
    return pieces


def chunk_text(text, max_words=200, overlap_words=30):
    """Split text into overlapping chunks of roughly max_words words."""
    text = text.replace("\r\n", "\n")

    # 1. Paragraphs: split on blank lines, flatten inner whitespace
    paragraphs = [re.sub(r"\s+", " ", p).strip()
                  for p in re.split(r"\n\s*\n", text)]
    paragraphs = [p for p in paragraphs if p]

    # 2. Make sure no single unit is bigger than max_words
    units = []
    for p in paragraphs:
        if len(p.split()) <= max_words:
            units.append(p)
        else:
            units.extend(_split_long(p, max_words))

    # 3. Pack units into chunks, carrying an overlap into each new chunk
    chunks = []
    current = []
    current_len = 0
    for unit in units:
        n = len(unit.split())
        if current and current_len + n > max_words:
            chunk = " ".join(current)
            chunks.append(chunk)
            tail = " ".join(chunk.split()[-overlap_words:]) if overlap_words else ""
            current = [tail] if tail else []
            current_len = len(tail.split())
        current.append(unit)
        current_len += n

    if current:
        chunks.append(" ".join(current))
    return chunks

if __name__ == "__main__":
    # Quick self-test. Runs only when you execute: python rag.py
    print("Chat test:", ask_llm("Reply with exactly one word: ready"))

    vectors = embed_texts(["hello world", "good morning"], "RETRIEVAL_DOCUMENT")
    print("Embedding test: got", len(vectors), "vectors,",
          len(vectors[0]), "numbers each")