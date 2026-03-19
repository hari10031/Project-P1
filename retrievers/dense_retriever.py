"""
Dense retriever using ChromaDB for vector similarity search.
"""
import uuid
import logging
from typing import Any
import chromadb
from chromadb.config import Settings

from retrievers.base import BaseRetriever, RetrievalResult
from embeddings.base import BaseEmbedding
from config import CHROMA_DIR

logger = logging.getLogger(__name__)


class DenseRetriever(BaseRetriever):
    """ChromaDB-backed dense vector retriever."""

    def __init__(self, embedding_model: BaseEmbedding, collection_name: str = "rag_documents"):
        self._embedding = embedding_model
        self._collection_name = collection_name
        self._expected_dimension = embedding_model.dimension
        self._client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "embedding_dimension": self._expected_dimension},
        )
        # Validate existing collection dimension if it has documents
        self._validate_collection_dimension()

    def _validate_collection_dimension(self):
        """Validate existing collection matches embedding model, auto-recreate if not."""
        if self._collection.count() == 0:
            return  # Empty collection, no validation needed

        mismatch = False

        # Check stored dimension in collection metadata
        coll_meta = self._collection.metadata or {}
        stored_dim = coll_meta.get("embedding_dimension")

        if stored_dim is not None and int(stored_dim) != self._expected_dimension:
            mismatch = True

        # If no stored dimension, try to infer from a sample embedding
        if not mismatch and stored_dim is None:
            try:
                sample = self._collection.peek(limit=1)
                if sample and sample.get("embeddings") and len(sample["embeddings"]) > 0:
                    actual_dim = len(sample["embeddings"][0])
                    if actual_dim != self._expected_dimension:
                        mismatch = True
            except Exception as e:
                logger.warning(f"Could not validate collection dimension: {e}")

        if mismatch:
            logger.warning(
                f"Dimension mismatch in collection '{self._collection_name}' "
                f"(stored={stored_dim}, expected={self._expected_dimension}). "
                f"Auto-recreating collection."
            )
            self._client.delete_collection(self._collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine", "embedding_dimension": self._expected_dimension},
            )

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if self._collection.count() == 0:
            return []

        query_embedding = self._embedding.embed_query(query)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieval_results = []
        if results and results["documents"]:
            for doc, meta, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # ChromaDB cosine distance → similarity score
                score = 1.0 - distance
                retrieval_results.append(
                    RetrievalResult(
                        text=doc,
                        score=score,
                        metadata=meta or {},
                        chunk_id=meta.get("chunk_id", ""),
                        source_file=meta.get("source_file", ""),
                    )
                )

        return retrieval_results

    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ):
        if not texts:
            return

        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]
        if metadatas is None:
            metadatas = [{} for _ in texts]

        # Add chunk_id to metadata
        for i, meta in enumerate(metadatas):
            if "chunk_id" not in meta:
                meta["chunk_id"] = ids[i]

        embeddings = self._embedding.embed_texts(texts)

        # Validate embedding dimensions
        if embeddings and len(embeddings[0]) != self._expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._expected_dimension}, "
                f"got {len(embeddings[0])}. This may indicate an embedding model mismatch."
            )

        # ChromaDB batch limit is ~5000
        batch_size = 4096
        for start in range(0, len(texts), batch_size):
            end = start + batch_size
            self._collection.upsert(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

    def document_count(self) -> int:
        return self._collection.count()

    def clear(self):
        """Delete and recreate the collection."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine", "embedding_dimension": self._expected_dimension},
        )
