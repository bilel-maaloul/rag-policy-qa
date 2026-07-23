"""Main RAG system orchestration."""
import time
from src.core.config import Config, load_config
from src.core.models import Answer, Chunk
from src.core. cache import Cache
from src.ingestion. pipeline import IngestionPipeline
from src.retrieval.retrieval import Retriever
from src.answering.generator import AnswerGenerator


class RAGSystem: 
    """Complete RAG system for policy QA."""

    def __init__(self, config: Config | None = None):
        self.config = config or load_config()
        self.cache = Cache() if self.config.cache_enabled else None
        
        # Initialize components
        self.ingestion = IngestionPipeline(self.config, self.cache)
        self.retriever = Retriever(self.config, self.cache)
        self.generator = AnswerGenerator(
            self.config.answering,
            self.config.openai_api_key,
        )
        
        self.chunks:  list[Chunk] = []
        self._indexed = False

    def ingest(self) -> int:
        """Ingest documents and build index."""
        self.chunks = self.ingestion.run()
        self. retriever.index(self.chunks)
        self._indexed = True
        return len(self.chunks)

    def query(self, question: str, use_fallback: bool = True) -> Answer:
        """Answer a question using the RAG pipeline."""
        if not self._indexed:
            raise RuntimeError("Must call ingest() before querying")

        # Retrieve relevant chunks
        if use_fallback: 
            results = self.retriever.retrieve_with_fallback(question)
        else:
            results = self.retriever.retrieve(question)

        # Generate answer
        answer = self.generator.generate(question, results)
        
        return answer

    def query_json(self, question:  str) -> dict:
        """Query and return JSON-serializable result."""
        return self.query(question).to_dict()