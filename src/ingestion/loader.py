"""Document loading from various formats."""
import os
from pathlib import Path
from typing import Iterator
from src.core.models import Document


class DocumentLoader:
    """Load documents from a directory."""

    SUPPORTED_EXTENSIONS = {".md", ".txt", ".markdown"}

    def __init__(self, docs_path: str):
        self.docs_path = Path(docs_path)

    def load_all(self) -> list[Document]:
        """Load all supported documents from the directory."""
        documents = []
        for doc in self._iterate_files():
            documents.append(doc)
        return documents

    def _iterate_files(self) -> Iterator[Document]:
        """Iterate through all supported files."""
        if not self.docs_path.exists():
            raise FileNotFoundError(f"Documents path not found: {self. docs_path}")

        for file_path in sorted(self.docs_path.iterdir()):
            if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                yield self._load_file(file_path)

    def _load_file(self, file_path: Path) -> Document:
        """Load a single file into a Document."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        return Document(
            id=file_path. stem,
            content=content,
            metadata={
                "filename": file_path. name,
                "extension": file_path. suffix,
                "size_bytes": file_path.stat().st_size,
            },
            source_path=str(file_path),
        )