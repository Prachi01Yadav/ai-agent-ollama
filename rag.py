import os
import chromadb
from dotenv import load_dotenv

load_dotenv()  # Load settings from .env

KB_FOLDER = os.getenv("KB_FOLDER", "knowledge_base")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "chroma_db")
COLLECTION_NAME = "zorvex_kb"


# Load all .txt documents from the knowledge base folder
def load_documents(kb_folder=KB_FOLDER):
    documents = []
    for filename in sorted(os.listdir(kb_folder)):
        if filename.endswith(".txt"):
            path = os.path.join(kb_folder, filename)
            with open(path, "r", encoding="utf-8") as f:
                documents.append({"source": filename, "text": f.read()})
    return documents


# Split one document into paragraph chunks (one section = one chunk)
def chunk_document(document):
    chunks = []
    chunk_id = 0
    for part in document["text"].split("\n\n"):
        cleaned = part.strip()
        if cleaned:
            chunks.append(
                {
                    "id": f"{document['source']}#{chunk_id}",
                    "source": document["source"],
                    "chunk_id": chunk_id,
                    "text": cleaned,
                }
            )
            chunk_id += 1
    return chunks


def create_chunks():
    documents = load_documents(KB_FOLDER)
    chunks = []
    for doc in documents:
        chunks.extend(chunk_document(doc))
    return chunks


# Connect to a persistent ChromaDB database on disk
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def init_vector_store():
    if collection.count() == 0:
        chunks = create_chunks()
        collection.add(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[
                {"source": c["source"], "chunk_id": c["chunk_id"]} for c in chunks
            ],
        )
        print(f"Indexed {len(chunks)} chunks into ChromaDB at {CHROMA_DB_PATH}.")
    else:
        print(f"Loaded {collection.count()} chunks from ChromaDB at {CHROMA_DB_PATH}.")


init_vector_store()


# Search top_k most relevant chunks for a user query
def search(query, top_k=3):
    raw = collection.query(query_texts=[query], n_results=top_k)

    documents = raw["documents"][0]
    metadatas = raw["metadatas"][0]
    distances = raw["distances"][0]

    results = []
    for text, meta, distance in zip(documents, metadatas, distances):
        results.append(
            {
                "score": float(1.0 - distance),
                "source": meta["source"],
                "text": text,
                "size": len(text),
                "chunk_id": meta["chunk_id"],
            }
        )

    return results
