"""Main retrieval orchestration."""
from src. core.config import Config
from src.core. models import Chunk, RetrievalResult
from src.ingestion.embedder import Embedder
from src.retrieval.vector_store import VectorStore
from src.retrieval.reranker import Reranker
from src.retrieval.query_rewriter import QueryRewriter
from src.core.cache import Cache


class Retriever: 
    """Orchestrates the full retrieval pipeline."""

    def __init__(self, config:  Config, cache: Cache | None = None):
        self.config = config
        self. vector_store = VectorStore()
        self.embedder = Embedder(
            config.embedding,
            config.openai_api_key,
            cache if config.cache_enabled else None,
        )
        self.reranker = Reranker(config. answering, config. openai_api_key)
        self.query_rewriter = QueryRewriter(config.answering, config.openai_api_key)

    def index(self, chunks: list[Chunk]) -> None:
        """Index chunks for retrieval."""
        self.vector_store.add_chunks(chunks)

    def retrieve(
        self,
        query: str,
        use_rewriting: bool = False,
    ) -> list[RetrievalResult]: 
        """Retrieve relevant chunks for a query."""
        # Optionally rewrite query
        effective_query = query
        if use_rewriting:
            effective_query = self. query_rewriter. rewrite(query)

        # Generate query embedding
        query_embedding = self.embedder.embed_query(effective_query)

        # Initial retrieval
        results = self.vector_store.search(
            query_embedding,
            top_k=self.config. retrieval.top_k,
        )

        # Filter by similarity threshold
        results = [
            r for r in results
            if r.score >= self.config. retrieval.similarity_threshold
        ]

        # Optional reranking
        if self.config.retrieval.use_reranking and results:
            results = self.reranker.rerank(
                query,
                results,
                top_k=self.config.retrieval.rerank_top_k,
            )

        return results

    def retrieve_with_fallback(self, query: str) -> list[RetrievalResult]: 
        """Retrieve with query rewriting fallback if initial retrieval is weak."""
        results = self.retrieve(query, use_rewriting=False)
        
        # If results are weak, try with query rewriting
        if not results or all(r.score < 0.5 for r in results):
            results = self. retrieve(query, use_rewriting=True)
        
        return results