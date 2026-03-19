"""
Caching utilities using diskcache for persistent caching.
"""
import hashlib
import json
from typing import Any, Callable
from pathlib import Path

from config import CACHE_DIR, CACHE_TTL_EMBEDDINGS, CACHE_TTL_RETRIEVAL, CACHE_TTL_LLM

try:
    import diskcache
    DISKCACHE_AVAILABLE = True
except ImportError:
    DISKCACHE_AVAILABLE = False


def _make_key(*args, **kwargs) -> str:
    """Create a deterministic cache key from arguments."""
    raw = json.dumps({"args": [str(a) for a in args], "kwargs": {k: str(v) for k, v in sorted(kwargs.items())}}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


class CacheManager:
    """
    Disk-based cache manager with TTL support.
    Falls back to a simple in-memory dict if diskcache is not installed.
    """

    def __init__(self, namespace: str = "default", cache_dir: Path = CACHE_DIR):
        self.namespace = namespace
        if DISKCACHE_AVAILABLE:
            self._cache = diskcache.Cache(str(cache_dir / namespace))
        else:
            self._cache: dict[str, Any] = {}

    def get(self, key: str) -> Any | None:
        """Get value from cache. Returns None on miss."""
        try:
            if DISKCACHE_AVAILABLE:
                val = self._cache.get(key, default=None)
            else:
                val = self._cache.get(key)
            return val
        except Exception:
            return None

    def set(self, key: str, value: Any, ttl: int | None = None):
        """Set value in cache with optional TTL (seconds)."""
        try:
            if DISKCACHE_AVAILABLE:
                self._cache.set(key, value, expire=ttl)
            else:
                self._cache[key] = value
        except Exception:
            pass

    def delete(self, key: str):
        try:
            if DISKCACHE_AVAILABLE:
                self._cache.delete(key)
            else:
                self._cache.pop(key, None)
        except Exception:
            pass

    def clear(self):
        try:
            self._cache.clear()
        except Exception:
            pass

    @staticmethod
    def make_key(*args, **kwargs) -> str:
        return _make_key(*args, **kwargs)


# Pre-instantiated caches for common use
embedding_cache = CacheManager("embeddings")
retrieval_cache = CacheManager("retrieval")
llm_cache = CacheManager("llm_responses")
