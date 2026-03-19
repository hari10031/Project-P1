"""
Nebius API based embedding (Qwen / BGE models).
"""
import os
import logging
import requests
from embeddings.base import BaseEmbedding
from utils.cache import embedding_cache, CacheManager
from config import CACHE_TTL_EMBEDDINGS

logger = logging.getLogger(__name__)


class NebiusEmbedding(BaseEmbedding):
    """Embedding via Nebius API (OpenAI-compatible endpoint)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-en-icl",
        api_key: str | None = None,
        base_url: str | None = None,
        dim: int = 4096,
    ):
        self._model_name = model_name
        self._api_key = api_key or os.getenv("NEBIUS_API_KEY", "")
        self._base_url = (base_url or os.getenv("NEBIUS_BASE_URL", "https://api.studio.nebius.com/v1/")).rstrip("/")
        self._dimension = dim

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        # Check cache
        cache_keys = [CacheManager.make_key(self._model_name, t) for t in texts]
        results = [None] * len(texts)
        texts_to_embed = []
        indices_to_embed = []

        for i, (text, key) in enumerate(zip(texts, cache_keys)):
            cached = embedding_cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                texts_to_embed.append(text)
                indices_to_embed.append(i)

        if texts_to_embed:
            # Batch in groups of 32
            batch_size = 32
            for batch_start in range(0, len(texts_to_embed), batch_size):
                batch = texts_to_embed[batch_start:batch_start + batch_size]
                batch_indices = indices_to_embed[batch_start:batch_start + batch_size]

                try:
                    resp = requests.post(
                        f"{self._base_url}/embeddings",
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": self._model_name,
                            "input": batch,
                        },
                        timeout=60,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    embeddings = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]

                    for idx, emb in zip(batch_indices, embeddings):
                        results[idx] = emb
                        embedding_cache.set(cache_keys[idx], emb, ttl=CACHE_TTL_EMBEDDINGS)

                except Exception as e:
                    # Log warning and fill with zero vectors on failure
                    logger.warning(
                        f"Nebius embedding API failed for batch of {len(batch)} texts: {e}. "
                        f"Using zero vectors as fallback - retrieval quality will be degraded."
                    )
                    for idx in batch_indices:
                        results[idx] = [0.0] * self.dimension

        return results
