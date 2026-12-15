from app.rag.embeddings import cosine_similarity, get_embedder

e = get_embedder()
docs = e.embed_documents([
    "Install the Veeam backup proxy and check the required ports.",
    "Chocolate cake recipe with cocoa and sugar.",
])
q = e.embed_query("what ports does a backup proxy need?")
print("model:", e.model_name, "| vector size:", len(q))
print("related score:  ", round(cosine_similarity(q, docs[0]), 3))
print("unrelated score:", round(cosine_similarity(q, docs[1]), 3))