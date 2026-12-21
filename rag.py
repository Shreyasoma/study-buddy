import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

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

if __name__ == "__main__":
    # Quick self-test. Runs only when you execute: python rag.py
    print("Chat test:", ask_llm("Reply with exactly one word: ready"))

    vectors = embed_texts(["hello world", "good morning"], "RETRIEVAL_DOCUMENT")
    print("Embedding test: got", len(vectors), "vectors,",
          len(vectors[0]), "numbers each")