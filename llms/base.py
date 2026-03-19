"""
Abstract base class for LLM clients.
"""
from abc import ABC, abstractmethod
from typing import Generator


class BaseLLM(ABC):
    """Unified interface for all LLM providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider name."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name."""
        ...

    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "", **kwargs) -> str:
        """Generate a complete response (non-streaming)."""
        ...

    @abstractmethod
    def stream(self, prompt: str, system_prompt: str = "", **kwargs) -> Generator[str, None, None]:
        """Stream response tokens as a generator."""
        ...

    def is_available(self) -> bool:
        """Check if the LLM is reachable / configured."""
        try:
            self.generate("Say 'ok'.", system_prompt="Reply with only 'ok'.")
            return True
        except Exception:
            return False
