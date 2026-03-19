from llms.base import BaseLLM
from llms.ollama_client import OllamaLLM
from llms.nebius_client import NebiusLLM
from llms.gemini_client import GeminiLLM


def get_llm(name: str) -> BaseLLM:
    """Factory function to get an LLM client by config name."""
    from config import LLM_PROVIDERS
    cfg = LLM_PROVIDERS.get(name)
    if cfg is None:
        raise ValueError(f"Unknown LLM provider: {name}")

    if cfg["type"] == "ollama":
        return OllamaLLM(
            base_url=cfg.get("base_url", "http://localhost:11434"),
            model=cfg.get("default_model", "llama3.2"),
        )
    elif cfg["type"] == "nebius":
        return NebiusLLM(
            api_key=cfg.get("api_key", ""),
            base_url=cfg.get("base_url", ""),
            model=cfg.get("default_model", ""),
        )
    elif cfg["type"] == "gemini":
        return GeminiLLM(
            api_key=cfg.get("api_key", ""),
            model=cfg.get("default_model", "gemini-2.0-flash"),
        )
    else:
        raise ValueError(f"Unknown LLM type: {cfg['type']}")
