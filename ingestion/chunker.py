"""
Text chunking strategies for document processing.
"""
import hashlib
from dataclasses import dataclass
from typing import Any

from config import CHUNK_SIZE, CHUNK_OVERLAP


@dataclass
class TextChunk:
    """A chunk of text with metadata."""
    text: str
    chunk_id: str
    metadata: dict[str, Any]


class TextChunker:
    """
    Splits documents into overlapping chunks for embedding.
    Uses character-based chunking with sentence-aware boundaries.
    """

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, base_metadata: dict[str, Any] | None = None) -> list[TextChunk]:
        """Split text into overlapping chunks."""
        if not text or not text.strip():
            return []

        base_metadata = base_metadata or {}
        text = text.strip()

        # Build a unique prefix using source_file + row_index (if present)
        source = base_metadata.get("source_file", "doc")
        row_idx = base_metadata.get("row_index", "")
        page_num = base_metadata.get("page_number", "")
        # Create a short hash from the text to guarantee uniqueness
        text_hash = hashlib.md5(text.encode()).hexdigest()[:8]
        id_prefix = f"{source}_r{row_idx}" if row_idx != "" else f"{source}_p{page_num}" if page_num != "" else f"{source}_{text_hash}"

        # If text is shorter than chunk size, return as single chunk
        if len(text) <= self.chunk_size:
            return [
                TextChunk(
                    text=text,
                    chunk_id=f"{id_prefix}_chunk_0",
                    metadata={**base_metadata, "chunk_index": 0, "total_chunks": 1},
                )
            ]

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at a sentence boundary
            if end < len(text):
                # Look for sentence boundaries near the end (ordered by preference)
                for sep in [". ", ".\n", "\n\n", "\n", ", ", " "]:
                    boundary = text.rfind(sep, start + self.chunk_size // 2, end)
                    if boundary != -1:
                        end = boundary + len(sep)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        chunk_id=f"{id_prefix}_chunk_{chunk_index}",
                        metadata={
                            **base_metadata,
                            "chunk_index": chunk_index,
                            "char_start": start,
                            "char_end": end,
                        },
                    )
                )
                chunk_index += 1

            start = end - self.chunk_overlap
            if start >= len(text):
                break

        # Update total_chunks in all metadata
        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    def chunk_documents(self, documents: list[dict]) -> list[TextChunk]:
        """
        Chunk a list of documents.
        Each document should have 'text' and optionally 'metadata' keys.
        """
        all_chunks = []
        for doc in documents:
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            all_chunks.extend(self.chunk_text(text, metadata))
        return all_chunks
