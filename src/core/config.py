"""Configuration management for the RAG system."""
from dataclasses import dataclass, field


@dataclass
class EmbeddingConfig: 
    model: str = "text-embedding-3-small"
    dimensions: int = 1536
    batch_size:  int = 100


@dataclass
class RetrievalConfig:
    top_k: int = 5
    rerank_top_k:  int = 3
    similarity_threshold:  float = 0.3
    use_reranking: bool = True


@dataclass
class AnsweringConfig: 
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens:  int = 1024
    confidence_threshold: float = 0.6
    contradiction_threshold: float = 0.7


@dataclass
class ChunkingConfig: 
    chunk_size: int = 512
    chunk_overlap: int = 50
    min_chunk_size: int = 100


# =====================================================
# PUT YOUR OPENAI API KEY BELOW (between the quotes)
# =====================================================
OPENAI_API_KEY = "put your key here"
# =====================================================


@dataclass
class Config:
    embedding:  EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    answering: AnsweringConfig = field(default_factory=AnsweringConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    openai_api_key: str = OPENAI_API_KEY
    cache_enabled: bool = True
    docs_path: str = "docs"
    index_path: str = ". cache/index"


def load_config() -> Config:
    """Load configuration."""
    return Config()