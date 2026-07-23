"""Simple in-memory vector store with cosine similarity."""
import numpy as np
from typing import Optional
from src.core. models import Chunk, RetrievalResult


class VectorStore: 
    """In-memory vector store for chunk retrieval."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self. embeddings: Optional[np.ndarray] = None

    def add_chunks(self, chunks:  list[Chunk]) -> None:
        """Add chunks to the vector store."""
        self.chunks = chunks
        embeddings = [c.embedding for c in chunks if c.embedding]
        if embeddings:
            self. embeddings = np. array(embeddings)

    def search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[RetrievalResult]:
        """Search for similar chunks using cosine similarity."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        query_vec = np.array(query_embedding)
        
        # Cosine similarity
        similarities = self._cosine_similarity(query_vec, self.embeddings)
        
        # Get top-k indices
        top_indices = np. argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            score = float(similarities[idx])
            results.append(RetrievalResult(
                chunk=chunk,
                score=score,
                doc_name=chunk.metadata.get("doc_title", chunk. doc_id),
            ))
        
        return results

    def _cosine_similarity(
        self, query:  np.ndarray, embeddings: np. ndarray
    ) -> np.ndarray:
        """Compute cosine similarity between query and all embeddings."""
        query_norm = query / (np.linalg.norm(query) + 1e-10)
        embeddings_norm = embeddings / (
            np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
        )
        return np.dot(embeddings_norm, query_norm)