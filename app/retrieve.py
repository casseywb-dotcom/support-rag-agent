"""Retrieval: embed the question and similarity-search Chroma.

The question must be embedded with the SAME model used for the documents
(all-MiniLM-L6-v2), otherwise the vectors live in different spaces and
similarity scores are meaningless.
"""
import math
import os

import chromadb
from dotenv import load_dotenv
from fastembed import TextEmbedding

load_dotenv()

_model = None
_collection = None


def _get_model_and_collection():
    """Load the embedding model and Chroma collection once, then reuse."""
    global _model, _collection
    if _model is None:
        _model = TextEmbedding(
            os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        )
    if _collection is None:
        client = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", "./chroma_db"))
        _collection = client.get_collection("support_docs")
    return _model, _collection


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def retrieve(question: str, top_k: int = 4) -> list[dict]:
    """Return [{'source': ..., 'text': ..., 'score': float}, ...] best-first.

    Score is cosine similarity (higher = closer in meaning). Chroma's
    default distance for normalized embeddings is squared L2, where
    distance = 2 - 2*cosine, so cosine = 1 - distance/2.
    """
    model, collection = _get_model_and_collection()
    query_embedding = [_normalize(next(iter(model.embed([question]))).tolist())]
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        passages.append(
            {
                "source": metadata["source"],
                "text": text,
                "score": round(1 - distance / 2, 4),
            }
        )
    return passages
