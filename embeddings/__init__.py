from embeddings.base import BaseEmbedding
from embeddings.minilm_embedding import MiniLMEmbedding
from embeddings.nebius_embedding import NebiusEmbedding


def get_embedding_model(name: str) -> BaseEmbedding:
    """Factory function to get an embedding model by config name."""
    from config import EMBEDDING_MODELS
    cfg = EMBEDDING_MODELS.get(name)
    if cfg is None:
        raise ValueError(f"Unknown embedding model: {name}")

    if cfg["type"] == "sentence_transformer":
        return MiniLMEmbedding(model_name=cfg["model_name"])
    elif cfg["type"] == "nebius":
        return NebiusEmbedding(model_name=cfg["model_name"], dim=cfg.get("dimension", 4096))
    else:
        raise ValueError(f"Unknown embedding type: {cfg['type']}")
