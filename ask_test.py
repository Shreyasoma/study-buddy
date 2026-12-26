import os
from rag import (load_text, chunk_text, build_index, save_index,
                 load_index, answer_question)

PATH = "sample_docs/notes.pdf"

if os.path.exists("index_cache_vectors.npy"):
    index = load_index()
else:
    index = build_index(chunk_text(load_text(PATH)))
    save_index(index)

while True:
    q = input("\nQuestion (or 'quit'): ").strip()
    if q.lower() == "quit":
        break
    result = answer_question(q, index)
    print(f"\nfound={result['found']}  top_score={result['top_score']:.3f}")
    print("ANSWER:", result["answer"])
    for s in result["sources"]:
        print(f"  [{s['number']}] chunk {s['chunk_id']} (score {s['score']:.3f}): "
              f"{s['text'][:120]}...")
    if "error" in result:
        print("ERROR DETAIL:", result["error"])