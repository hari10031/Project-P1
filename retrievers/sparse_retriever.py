"""
Sparse retriever using BM25 (rank_bm25).
"""
import json
import re
import pickle
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from retrievers.base import BaseRetriever, RetrievalResult
from config import BM25_DIR


class SparseRetriever(BaseRetriever):
    """BM25-based sparse text retriever."""

    def __init__(self, index_name: str = "default"):
        self._index_name = index_name
        self._index_path = Path(BM25_DIR) / f"{index_name}.pkl"
        self._docs: list[str] = []
        self._metadatas: list[dict[str, Any]] = []
        self._ids: list[str] = []
        self._id_set: set[str] = set()  # For O(1) deduplication lookup
        self._bm25: BM25Okapi | None = None
        self._load_index()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple whitespace + lowercased tokenizer."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return text.split()

    def _build_index(self):
        if self._docs:
            tokenized = [self._tokenize(doc) for doc in self._docs]
            self._bm25 = BM25Okapi(tokenized)
        else:
            self._bm25 = None

    def _save_index(self):
        data = {
            "docs": self._docs,
            "metadatas": self._metadatas,
            "ids": self._ids,
        }
        with open(self._index_path, "wb") as f:
            pickle.dump(data, f)

    def _load_index(self):
        if self._index_path.exists():
            try:
                with open(self._index_path, "rb") as f:
                    data = pickle.load(f)
                self._docs = data.get("docs", [])
                self._metadatas = data.get("metadatas", [])
                self._ids = data.get("ids", [])
                self._id_set = set(self._ids)  # Rebuild id set from loaded data
                self._build_index()
            except Exception:
                self._docs = []
                self._metadatas = []
                self._ids = []
                self._id_set = set()
                self._bm25 = None

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if not self._bm25 or not self._docs:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        max_score = max(scores) if max(scores) > 0 else 1.0
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            meta = self._metadatas[idx] if idx < len(self._metadatas) else {}
            results.append(
                RetrievalResult(
                    text=self._docs[idx],
                    score=scores[idx] / max_score,  # Normalize to [0, 1]
                    metadata=meta,
                    chunk_id=meta.get("chunk_id", self._ids[idx] if idx < len(self._ids) else ""),
                    source_file=meta.get("source_file", ""),
                )
            )

        return results

    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ):
        if not texts:
            return
        import uuid
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]
        if metadatas is None:
            metadatas = [{} for _ in texts]

        # Deduplicate: update existing or add new
        new_texts, new_metadatas, new_ids = [], [], []
        for text, meta, doc_id in zip(texts, metadatas, ids):
            if doc_id in self._id_set:
                # Update existing document
                try:
                    idx = self._ids.index(doc_id)
                    self._docs[idx] = text
                    self._metadatas[idx] = meta
                except ValueError:
                    pass  # ID in set but not in list (inconsistent state), skip
            else:
                # Add new document
                new_texts.append(text)
                new_metadatas.append(meta)
                new_ids.append(doc_id)
                self._id_set.add(doc_id)

        if new_texts:
            self._docs.extend(new_texts)
            self._metadatas.extend(new_metadatas)
            self._ids.extend(new_ids)

        # Rebuild index if any changes
        if new_texts or any(doc_id in self._id_set for doc_id in ids):
            self._build_index()
            self._save_index()

    def document_count(self) -> int:
        return len(self._docs)

    def clear(self):
        self._docs = []
        self._metadatas = []
        self._ids = []
        self._id_set = set()
        self._bm25 = None
        if self._index_path.exists():
            self._index_path.unlink()
