"""Complete ingestion pipeline."""
from src.core.config import Config
from src.core.models import Chunk
from src.core. cache import Cache
from src.ingestion. loader import DocumentLoader
from src.ingestion.chunker import TextChunker
from src.ingestion. embedder import Embedder


class IngestionPipeline:
    """Orchestrates document loading, chunking, and embedding."""

    def __init__(self, config: Config, cache: Cache | None = None):
        self.config = config
        self. loader = DocumentLoader(config.docs_path)
        self.chunker = TextChunker(config.chunking)
        self.embedder = Embedder(
            config.embedding,
            config.openai_api_key,
            cache if config.cache_enabled else None,
        )

    def run(self) -> list[Chunk]:
        """Execute the full ingestion pipeline."""
        # Load documents
        documents = self. loader.load_all()
        print(f"Loaded {len(documents)} documents")

        # Chunk documents
        all_chunks = []
        for doc in documents:
            chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(chunks)
        print(f"Created {len(all_chunks)} chunks")

        # Generate embeddings
        all_chunks = self.embedder.embed_chunks(all_chunks)
        print(f"Generated embeddings for all chunks")

        return all_chunks