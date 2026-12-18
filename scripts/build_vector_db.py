
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Project paths
ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "processed" / "rag_documents.jsonl"
DB_PATH = ROOT / "data" / "vector_store" / "chroma_db"

DB_PATH.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "medico_knowledge"


def main():
    print("Loading RAG documents...")

    documents = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                documents.append(json.loads(line))

    print(f"Loaded {len(documents)} documents.")

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [doc["text"] for doc in documents]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(path=str(DB_PATH))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print("Saving documents and embeddings...")

    for start in range(0, len(documents), 100):
        batch = documents[start:start + 100]

        collection.upsert(
            ids=[doc["id"] for doc in batch],
            documents=[doc["text"] for doc in batch],
            metadatas=[
                {
                    key: (
                        ", ".join(map(str, value))
                        if isinstance(value, list)
                        else value
                    )
                    for key, value in doc["metadata"].items()
                }
                for doc in batch
            ],
            embeddings=embeddings[start:start + len(batch)].tolist()
        )

    print("\nVECTOR DATABASE CREATED SUCCESSFULLY")
    print("Collection:", COLLECTION_NAME)
    print("Total documents:", collection.count())
    print("Database location:", DB_PATH)


if __name__ == "__main__":
    main()
