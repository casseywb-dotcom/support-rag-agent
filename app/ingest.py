"""Ingest support documents into the vector store.

Reads every .md file in data/sample_docs/, splits it into overlapping
chunks, embeds the chunks locally with all-MiniLM-L6-v2 via fastembed
(ONNX runtime — same model, a fraction of the memory of PyTorch, which
is what lets this run on a 512 MB free-tier instance), and stores them
in Chroma with their source filename for citations.
"""
import math
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from fastembed import TextEmbedding

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "data" / "sample_docs"


def load_documents(docs_dir: Path = DOCS_DIR) -> list[dict]:
    """Return [{'source': filename, 'text': ...}] for each sample doc."""
    return [
        {"source": p.name, "text": p.read_text(encoding="utf-8")}
        for p in sorted(docs_dir.glob("*.md"))
    ]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into chunks of ~chunk_size characters.

    Consecutive chunks overlap by `overlap` characters, so an idea split
    across a boundary still appears whole in at least one chunk.
    Empty/whitespace-only text returns [].
    """
    if not text.strip():
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def embed_and_store(documents: list[dict]) -> int:
    """Chunk every document, embed chunks, store in Chroma with source
    metadata. Return the total number of chunks stored."""
    model = TextEmbedding(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    client = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", "./chroma_db"))
    try:
        client.delete_collection("support_docs")
    except Exception:
        pass
    collection = client.create_collection("support_docs")

    ids, texts, metadatas = [], [], []
    for doc in documents:
        for i, chunk in enumerate(chunk_text(doc["text"])):
            ids.append(f"{doc['source']}-{i}")
            texts.append(chunk)
            metadatas.append({"source": doc["source"]})

    embeddings = []
    for e in model.embed(texts):
        v = e.tolist()
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        embeddings.append([x / norm for x in v])
    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    return len(texts)


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    count = embed_and_store(docs)
    print(f"Stored {count} chunks")
