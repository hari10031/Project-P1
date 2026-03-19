"""
Gemini LLM client with streaming support.
"""
import os
from typing import Generator
from llms.base import BaseLLM


class GeminiLLM(BaseLLM):
    """Google Gemini LLM client."""

    def __init__(self, api_key: str = "", model: str = "gemini-2.0-flash"):
        self._api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self._model = model
        self._genai = None
        self._base_client = None

    def _init_genai(self):
        """Initialize the genai module and configure API key."""
        if self._genai is None:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self._api_key)
                self._genai = genai
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Gemini: {e}")
        return self._genai

    def _get_client(self, system_prompt: str = ""):
        """Get a GenerativeModel with optional system instruction."""
        genai = self._init_genai()
        # Create model with system instruction if provided
        if system_prompt:
            return genai.GenerativeModel(
                self._model,
                system_instruction=system_prompt
            )
        else:
            # Cache base client without system instruction
            if self._base_client is None:
                self._base_client = genai.GenerativeModel(self._model)
            return self._base_client

    @property
    def provider_name(self) -> str:
        return "Gemini"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, prompt: str, system_prompt: str = "", **kwargs) -> str:
        try:
            client = self._get_client(system_prompt)
            response = client.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"[Gemini Error] {e}"

    def stream(self, prompt: str, system_prompt: str = "", **kwargs) -> Generator[str, None, None]:
        try:
            client = self._get_client(system_prompt)
            response = client.generate_content(prompt, stream=True)
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            yield f"[Gemini Error] {e}"

    def is_available(self) -> bool:
        return bool(self._api_key)
