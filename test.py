from reranker import Reranker
from retriever import Retriever

retriever = Retriever(collection="test")
reranker = Reranker()

docs = [
    ("Qdrant è un database vettoriale scritto in Rust.", "qdrant_it.txt"),
    ("A cross-encoder reranker scores query-document pairs jointly.", "reranker_en.txt"),
    ("La pasta alla carbonara si fa con guanciale, uova e pecorino.", "ricette.txt"),
    ("BM25 is a ranking function based on term frequency.", "bm25_en.txt"),
]
retriever.upsert([{"text": t, "source": s, "chunk_index": 0} for t, s in docs])

# domanda in italiano, la risposta giusta è in un documento inglese
query = "come funziona il reranking?"
candidates = retriever.retrieve(query, limit=30)
for h in reranker.rerank(query, candidates, top_k=3):
    print(f"{h.score:.3f}  [{h.payload['lang']}] {h.source}: {h.text}")

print(retriever.list_sources())
