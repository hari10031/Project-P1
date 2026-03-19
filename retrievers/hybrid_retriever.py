"""
Hybrid retriever combining dense and sparse retrieval with score fusion.
"""
import hashlib
from typing import Any

from retrievers.base import BaseRetriever, RetrievalResult
from retrievers.dense_retriever import DenseRetriever
from retrievers.sparse_retriever import SparseRetriever
from config import HYBRID_DENSE_WEIGHT, HYBRID_SPARSE_WEIGHT


class HybridRetriever(BaseRetriever):
    """
    Combines dense (vector) and sparse (BM25) retrieval results
    using weighted score fusion.
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        dense_weight: float = HYBRID_DENSE_WEIGHT,
        sparse_weight: float = HYBRID_SPARSE_WEIGHT,
    ):
        self._dense = dense_retriever
        self._sparse = sparse_retriever
        self._dense_weight = dense_weight
        self._sparse_weight = sparse_weight

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        # Retrieve more from each to allow fusion
        fetch_k = top_k * 2

        dense_results = self._dense.retrieve(query, top_k=fetch_k)
        sparse_results = self._sparse.retrieve(query, top_k=fetch_k)

        return self._fuse_results(dense_results, sparse_results, top_k)

    def _fuse_results(
        self,
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
        top_k: int,
    ) -> list[RetrievalResult]:
        """Weighted score fusion with deduplication."""
        scored: dict[str, dict] = {}

        def _get_dedup_key(r: RetrievalResult) -> str:
            """Use chunk_id if available, otherwise hash full text."""
            if r.chunk_id:
                return r.chunk_id
            return hashlib.sha256(r.text.encode()).hexdigest()[:16]

        # Process dense results
        for r in dense_results:
            key = _get_dedup_key(r)
            if key not in scored:
                scored[key] = {
                    "text": r.text,
                    "metadata": r.metadata,
                    "chunk_id": r.chunk_id,
                    "source_file": r.source_file,
                    "dense_score": 0.0,
                    "sparse_score": 0.0,
                }
            scored[key]["dense_score"] = max(scored[key]["dense_score"], r.score)

        # Process sparse results
        for r in sparse_results:
            key = _get_dedup_key(r)
            if key not in scored:
                scored[key] = {
                    "text": r.text,
                    "metadata": r.metadata,
                    "chunk_id": r.chunk_id,
                    "source_file": r.source_file,
                    "dense_score": 0.0,
                    "sparse_score": 0.0,
                }
            scored[key]["sparse_score"] = max(scored[key]["sparse_score"], r.score)

        # Compute fused scores
        fused = []
        for key, data in scored.items():
            fused_score = (
                self._dense_weight * data["dense_score"]
                + self._sparse_weight * data["sparse_score"]
            )
            fused.append(
                RetrievalResult(
                    text=data["text"],
                    score=fused_score,
                    metadata={
                        **data["metadata"],
                        "dense_score": round(data["dense_score"], 4),
                        "sparse_score": round(data["sparse_score"], 4),
                        "fusion_method": "weighted_sum",
                    },
                    chunk_id=data["chunk_id"],
                    source_file=data["source_file"],
                )
            )

        fused.sort(key=lambda x: x.score, reverse=True)
        return fused[:top_k]

    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ):
        self._dense.add_documents(texts, metadatas, ids)
        self._sparse.add_documents(texts, metadatas, ids)

    def document_count(self) -> int:
        return self._dense.document_count()
