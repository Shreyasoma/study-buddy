import numpy as np
from rag import load_index, embed_texts

# Part A: inspect the cached index
index = load_index()
v = index["vectors"]
print("Chunks:", len(index["chunks"]), "| vector table shape:", v.shape)
print("Any NaN values:", bool(np.isnan(v).any()))
print("First 5 vector lengths (should be about 1.0):",
      np.linalg.norm(v, axis=1)[:5])

for i in range(min(3, len(index["chunks"]))):
    print(f"\n--- chunk {i} (first 300 chars) ---")
    print(repr(index["chunks"][i][:300]))

# Part B: sanity-check the embedding model with no cache involved
texts = ["How do I reset my password?",
         "I forgot my login credentials",
         "The weather in Pune is warm in April"]
vecs = np.array(embed_texts(texts, "RETRIEVAL_DOCUMENT"), dtype=np.float32)
vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
print("\npassword vs credentials:", round(float(vecs[0] @ vecs[1]), 3))
print("password vs weather:   ", round(float(vecs[0] @ vecs[2]), 3))