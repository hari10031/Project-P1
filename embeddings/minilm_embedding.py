"""
Sentence-Transformers based embedding (all-MiniLM-L6-v2).
"""
from embeddings.base import BaseEmbedding
from utils.cache import embedding_cache, CacheManager
from config import CACHE_TTL_EMBEDDINGS

import streamlit as st


class MiniLMEmbedding(BaseEmbedding):
    """Local embedding using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = self._load_model()

    @staticmethod
    @st.cache_resource(show_spinner=False)
    def _load_model_static(model_name: str):
        # NOTE: model_name without underscore prefix ensures it's included in cache key
        # This guarantees different models are cached separately
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)

    def _load_model(self):
        return self._load_model_static(self._model_name)

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        # Check cache for each text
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

        # Embed uncached texts
        if texts_to_embed:
            embeddings = self._model.encode(
                texts_to_embed,
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).tolist()

            for idx, emb in zip(indices_to_embed, embeddings):
                results[idx] = emb
                embedding_cache.set(cache_keys[idx], emb, ttl=CACHE_TTL_EMBEDDINGS)

        return results
