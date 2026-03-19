"""
Ingestion processor — orchestrates loading, chunking, and indexing.
"""
import hashlib
import json
from pathlib import Path
from typing import Any

from ingestion.loader import DocumentLoader, LoadedDocument
from ingestion.chunker import TextChunker, TextChunk
from embeddings.base import BaseEmbedding
from retrievers.dense_retriever import DenseRetriever
from retrievers.sparse_retriever import SparseRetriever
from config import CHUNK_SIZE, CHUNK_OVERLAP, CACHE_DIR


class IngestionProcessor:
    """
    Orchestrates the full ingestion pipeline:
    1. Load documents from files
    2. Chunk documents
    3. Generate embeddings
    4. Store in vector DB and BM25 index
    Supports incremental updates (skips already-ingested chunks by hash).
    """

    def __init__(
        self,
        embedding_model: BaseEmbedding,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ):
        self._embedding = embedding_model
        self._dense = dense_retriever
        self._sparse = sparse_retriever
        self._chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._hash_file = Path(CACHE_DIR) / "ingested_hashes.json"
        self._ingested_hashes: set[str] = self._load_hashes()

    def _load_hashes(self) -> set[str]:
        """Load persisted hashes from disk."""
        if self._hash_file.exists():
            try:
                with open(self._hash_file, "r", encoding="utf-8") as f:
                    return set(json.load(f))
            except (json.JSONDecodeError, IOError):
                return set()
        return set()

    def _save_hashes(self):
        """Persist hashes to disk."""
        try:
            self._hash_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._hash_file, "w", encoding="utf-8") as f:
                json.dump(list(self._ingested_hashes), f)
        except IOError:
            pass  # Non-critical, continue without persistence

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def ingest_uploaded_file(self, uploaded_file, progress_callback=None) -> dict[str, Any]:
        """
        Ingest a Streamlit uploaded file.
        Returns info about what was processed.
        """
        filename = uploaded_file.name

        # Load
        if progress_callback:
            progress_callback(0.1, f"Loading {filename}...")
        documents = DocumentLoader.load(uploaded_file=uploaded_file)

        return self._process_documents(documents, filename, progress_callback)

    def ingest_file_path(self, file_path: str, progress_callback=None) -> dict[str, Any]:
        """Ingest a file from disk."""
        documents = DocumentLoader.load(file_path=file_path)
        from pathlib import Path
        filename = Path(file_path).name
        return self._process_documents(documents, filename, progress_callback)

    def _process_documents(
        self,
        documents: list[LoadedDocument],
        filename: str,
        progress_callback=None,
    ) -> dict[str, Any]:
        # Chunk
        if progress_callback:
            progress_callback(0.3, f"Chunking {filename}...")

        doc_dicts = [{"text": d.text, "metadata": d.metadata} for d in documents]
        chunks = self._chunker.chunk_documents(doc_dicts)

        # Filter already-ingested chunks (incremental)
        new_chunks = []
        for chunk in chunks:
            h = self._hash_text(chunk.text)
            if h not in self._ingested_hashes:
                new_chunks.append(chunk)
                self._ingested_hashes.add(h)

        if not new_chunks:
            return {
                "filename": filename,
                "total_documents": len(documents),
                "total_chunks": len(chunks),
                "new_chunks": 0,
                "status": "skipped (already ingested)",
            }

        # Prepare data
        texts = [c.text for c in new_chunks]
        ids = [c.chunk_id for c in new_chunks]
        metadatas = []
        for c in new_chunks:
            meta = {**c.metadata}
            meta["chunk_id"] = c.chunk_id
            meta["source_file"] = meta.get("source_file", filename)
            # Ensure all metadata values are strings (ChromaDB requirement)
            metadatas.append({k: str(v) for k, v in meta.items()})

        # Index in dense retriever
        if progress_callback:
            progress_callback(0.5, f"Embedding & indexing {len(new_chunks)} chunks...")
        self._dense.add_documents(texts=texts, metadatas=metadatas, ids=ids)

        # Index in sparse retriever
        if progress_callback:
            progress_callback(0.8, f"Building BM25 index...")
        self._sparse.add_documents(texts=texts, metadatas=metadatas, ids=ids)

        # Persist hashes after successful indexing
        self._save_hashes()

        if progress_callback:
            progress_callback(1.0, "Done!")

        return {
            "filename": filename,
            "total_documents": len(documents),
            "total_chunks": len(chunks),
            "new_chunks": len(new_chunks),
            "status": "success",
        }

    def get_stats(self) -> dict[str, Any]:
        return {
            "dense_count": self._dense.document_count(),
            "sparse_count": self._sparse.document_count(),
            "ingested_hashes": len(self._ingested_hashes),
        }
