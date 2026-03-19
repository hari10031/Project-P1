"""
Abstract base class for retrievers.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    """A single retrieved document chunk with metadata."""
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = ""
    source_file: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "score": round(self.score, 4),
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "metadata": self.metadata,
        }


class BaseRetriever(ABC):
    """Interface that all retrievers must implement."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Retrieve relevant documents for a query."""
        ...

    @abstractmethod
    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ):
        """Add documents to the retrieval index."""
        ...

    @abstractmethod
    def document_count(self) -> int:
        """Return the number of documents in the index."""
        ...
