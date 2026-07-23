"""Data models for the RAG system."""
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class RefusalReason(Enum):
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONTRADICTORY_SOURCES = "contradictory_sources"
    OUT_OF_SCOPE = "out_of_scope"
    LOW_CONFIDENCE = "low_confidence"


@dataclass
class Document:
    id: str
    content: str
    metadata: dict = field(default_factory=dict)
    source_path: str = ""


@dataclass
class Chunk:
    id: str
    doc_id: str
    content: str
    chunk_index: int
    start_char:  int
    end_char: int
    embedding: Optional[list[float]] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Citation:
    doc:  str
    chunk_id: int
    quote: str
    relevance_score: float = 0.0


@dataclass
class RetrievalResult: 
    chunk:  Chunk
    score: float
    doc_name: str


@dataclass
class Answer:
    answer:  str
    citations:  list[Citation]
    confidence: float
    refusal: bool
    refusal_reason: Optional[str] = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "citations":  [
                {"doc": c.doc, "chunk_id": c.chunk_id, "quote":  c.quote}
                for c in self.citations
            ],
            "confidence":  round(self.confidence, 3),
            "refusal": self.refusal,
            "refusal_reason":  self.refusal_reason,
            "latency_ms":  round(self.latency_ms, 2),
        }