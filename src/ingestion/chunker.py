"""Text chunking with overlap and metadata preservation."""
import re
from typing import Iterator
from src.core. models import Document, Chunk
from src.core. config import ChunkingConfig


class TextChunker: 
    """Chunk documents with configurable size and overlap."""

    def __init__(self, config: ChunkingConfig):
        self.chunk_size = config. chunk_size
        self.chunk_overlap = config.chunk_overlap
        self. min_chunk_size = config.min_chunk_size

    def chunk_document(self, document:  Document) -> list[Chunk]: 
        """Chunk a document into smaller pieces."""
        chunks = []
        text = document.content
        
        # Split by paragraphs first for more natural boundaries
        paragraphs = self._split_into_paragraphs(text)
        
        current_chunk = ""
        current_start = 0
        chunk_index = 0
        char_position = 0

        for para in paragraphs: 
            para_with_space = para + "\n\n"
            
            if len(current_chunk) + len(para_with_space) <= self.chunk_size:
                if not current_chunk: 
                    current_start = char_position
                current_chunk += para_with_space
            else:
                # Save current chunk if it meets minimum size
                if len(current_chunk. strip()) >= self.min_chunk_size:
                    chunks.append(self._create_chunk(
                        document, current_chunk.strip(), chunk_index, current_start
                    ))
                    chunk_index += 1
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + para_with_space
                current_start = char_position - len(overlap_text)
            
            char_position += len(para_with_space)

        # Don't forget the last chunk
        if len(current_chunk. strip()) >= self.min_chunk_size:
            chunks. append(self._create_chunk(
                document, current_chunk.strip(), chunk_index, current_start
            ))

        return chunks

    def _split_into_paragraphs(self, text: str) -> list[str]: 
        """Split text into paragraphs, preserving tables and lists."""
        # Split on double newlines but keep list items and tables together
        paragraphs = re.split(r'\n\n+', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def _get_overlap_text(self, text:  str) -> str:
        """Get the overlap portion from the end of text."""
        if len(text) <= self.chunk_overlap:
            return text
        
        # Try to break at sentence boundary
        overlap_region = text[-self. chunk_overlap:]
        sentence_break = overlap_region.find('. ')
        
        if sentence_break != -1:
            return overlap_region[sentence_break + 2:]
        return overlap_region

    def _create_chunk(
        self, doc: Document, content:  str, index: int, start:  int
    ) -> Chunk:
        """Create a Chunk object."""
        return Chunk(
            id=f"{doc.id}_chunk_{index}",
            doc_id=doc.id,
            content=content,
            chunk_index=index,
            start_char=start,
            end_char=start + len(content),
            metadata={**doc.metadata, "doc_title": doc.id},
        )