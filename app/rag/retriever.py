
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]

DB_PATH = ROOT / "data" / "vector_store" / "chroma_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "medico_knowledge"


class Retriever:

    def __init__(self):
        print("Loading embedding model...")

        self.model = SentenceTransformer(MODEL_NAME)

        self.client = chromadb.PersistentClient(
            path=str(DB_PATH)
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

        print("Retriever ready!")
        print("Available documents:", self.collection.count())

    def search(self, query, top_k=5):

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        retrieved = []

        for i in range(len(results["ids"][0])):

            retrieved.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved


if __name__ == "__main__":

    retriever = Retriever()

    query = "I have skin rash, blackheads and pus-filled pimples"

    results = retriever.search(query, top_k=5)

    print("\nUSER QUERY:", query)
    print("\nRETRIEVED DOCUMENTS:")

    for i, result in enumerate(results, 1):

        print(f"\n--- Result {i} ---")
        print("ID:", result["id"])
        print("Type:", result["metadata"]["doc_type"])
        print("Disease:", result["metadata"].get("disease", "N/A"))
        print("Distance:", round(result["distance"], 4))
        print("Text:", result["text"])
