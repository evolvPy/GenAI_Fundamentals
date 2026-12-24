# Lab L7 - Embeddings and vector stores: NumPy -> FAISS -> Chroma (tested: faiss 1.16, chromadb 1.5)
# Offline: we make embeddings with TF-IDF + SVD so nothing downloads.
# In Colab swap in:  from sentence_transformers import SentenceTransformer
#                    emb = SentenceTransformer("all-MiniLM-L6-v2").encode(docs, normalize_embeddings=True)
import numpy as np, faiss, chromadb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

docs = ["Library laptops can be borrowed for 7 days.", "The library opens at 8 am on weekdays.",
        "Exams are held in the main hall.", "Late assignments lose 10 percent per day.",
        "The cafeteria serves vegan lunch.", "Laptops must be returned to the library desk."]
meta = [{"topic": t} for t in ["library", "library", "exams", "grades", "food", "library"]]

vec = TfidfVectorizer().fit(docs)
svd = TruncatedSVD(n_components=4, random_state=0).fit(vec.transform(docs))
def embed(texts):
    e = svd.transform(vec.transform(texts)).astype("float32")
    return e / np.linalg.norm(e, axis=1, keepdims=True)
E = embed(docs); q = embed(["how long can I borrow a laptop"])
print("1) embeddings", E.shape, "unit length:", np.allclose(np.linalg.norm(E, axis=1), 1))

top = np.argsort(-(E @ q[0]))[:2]                          # 2. brute force with NumPy
print("2) numpy top-2:", top.tolist())

index = faiss.IndexFlatIP(E.shape[1]); index.add(E)        # 3. FAISS exact (inner product)
D, I = index.search(q, 2)
print("3) faiss top-2:", I[0].tolist(), "scores", [round(float(d), 3) for d in D[0]])

hnsw = faiss.IndexHNSWFlat(E.shape[1], 8, faiss.METRIC_INNER_PRODUCT)   # 4. approximate (HNSW)
hnsw.add(E); print("4) hnsw  top-2:", hnsw.search(q, 2)[1][0].tolist())

client = chromadb.EphemeralClient()                         # 5. Chroma with metadata
col = client.get_or_create_collection("campus", metadata={"hnsw:space": "cosine"})
col.add(ids=[f"d{i}" for i in range(len(docs))], embeddings=E.tolist(), documents=docs, metadatas=meta)
res = col.query(query_embeddings=q.tolist(), n_results=2)
print("5) chroma:", res["ids"][0], [round(d, 3) for d in res["distances"][0]], "(cosine DISTANCE: lower = closer)")

res = col.query(query_embeddings=q.tolist(), n_results=2, where={"topic": "grades"})  # 6. filter
print("6) filtered to topic=grades:", res["documents"][0])

col.update(ids=["d0"], documents=["Library laptops can be borrowed for 14 days."],    # 7. update
           embeddings=embed(["Library laptops can be borrowed for 14 days."]).tolist())
print("7) after update:", col.get(ids=["d0"])["documents"][0])
print("8) count:", col.count())
