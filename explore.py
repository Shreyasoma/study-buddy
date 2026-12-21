from rag import load_text, chunk_text

PATH = "sample_docs/full_syllabus_notes.pdf"

text = load_text(PATH)
print("Total words:", len(text.split()))

chunks = chunk_text(text)
print("Number of chunks:", len(chunks))

lengths = [len(c.split()) for c in chunks]
print("Shortest:", min(lengths), "| Longest:", max(lengths),
      "| Average:", sum(lengths) // len(lengths))

print("\n--- Chunk 0 ---\n", chunks[0])
print("\n--- Chunk 1 ---\n", chunks[1])

# Check the overlap: the end of chunk 0 should reappear at the start of chunk 1
print("\nEnd of chunk 0:  ...", " ".join(chunks[0].split()[-12:]))
print("Start of chunk 1:", " ".join(chunks[1].split()[:12]), "...")