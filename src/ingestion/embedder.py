"""Embedding generation using OpenAI API."""
from typing import Optional
from openai import OpenAI
from src.core.config import EmbeddingConfig
from src.core. models import Chunk
from src.core. cache import Cache


class Embedder:
    """Generate embeddings using OpenAI's embedding models."""

    def __init__(
        self,
        config: EmbeddingConfig,
        api_key: str,
        cache:  Optional[Cache] = None,
    ):
        self.config = config
        self.client = OpenAI(api_key=api_key)
        self.cache = cache

    def embed_chunks(self, chunks:  list[Chunk]) -> list[Chunk]:
        """Generate embeddings for a list of chunks."""
        for chunk in chunks: 
            embedding = self._get_embedding(chunk. content)
            chunk.embedding = embedding
        return chunks

    def embed_query(self, query:  str) -> list[float]:
        """Generate embedding for a query."""
        return self._get_embedding(query)

    def _get_embedding(self, text: str) -> list[float]: 
        """Get embedding with optional caching."""
        # Check cache first
        if self.cache:
            cached = self.cache.get("embedding", text)
            if cached: 
                return cached

        # Generate new embedding
        response = self.client. embeddings.create(
            model=self.config. model,
            input=text,
        )
        embedding = response.data[0].embedding

        # Cache the result
        if self. cache:
            self.cache.set("embedding", text, embedding)

        return embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in batches."""
        embeddings = []
        
        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i :  i + self.config.batch_size]
            
            # Check cache for each item
            batch_embeddings = []
            texts_to_embed = []
            indices_to_embed = []
            
            for j, text in enumerate(batch):
                if self.cache:
                    cached = self.cache.get("embedding", text)
                    if cached: 
                        batch_embeddings.append((j, cached))
                        continue
                texts_to_embed. append(text)
                indices_to_embed.append(j)
            
            # Embed uncached texts
            if texts_to_embed:
                response = self.client. embeddings.create(
                    model=self.config.model,
                    input=texts_to_embed,
                )
                for idx, (orig_idx, emb_data) in enumerate(
                    zip(indices_to_embed, response.data)
                ):
                    embedding = emb_data.embedding
                    batch_embeddings. append((orig_idx, embedding))
                    if self.cache:
                        self.cache.set("embedding", texts_to_embed[idx], embedding)
            
            # Sort by original index and extract embeddings
            batch_embeddings.sort(key=lambda x: x[0])
            embeddings. extend([emb for _, emb in batch_embeddings])
        
        return embeddings