import os
from rag import load_text, chunk_text, build_index, retrieve, save_index, load_index

PATH = "sample_docs/full_syllabus_notes.pdf"

if os.path.exists("index_cache_vectors.npy"):
    index = load_index()
    print("Loaded cached index:", len(index["chunks"]), "chunks")
else:
    chunks = chunk_text(load_text(PATH))
    print("Embedding", len(chunks), "chunks...")
    index = build_index(chunks)
    save_index(index)
    print("Index built and cached.")

print("Vector table shape:", index["vectors"].shape)

while True:
    question = input("\nQuestion (or 'quit'): ").strip()
    if question.lower() == "quit":
        break
    if not question:
        continue
    for score, chunk_id, text in retrieve(question, index, top_k=3):
        print(f"\n[chunk {chunk_id}] score {score:.3f}")
        print(text[:200], "...")