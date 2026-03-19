"""
Abstract base class for RAG pipelines.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generator

from retrievers.base import RetrievalResult
from utils.metrics import QueryMetrics


@dataclass
class PipelineResult:
    """Result from a pipeline execution."""
    response: str
    sources: list[RetrievalResult] = field(default_factory=list)
    metrics: QueryMetrics | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class BasePipeline(ABC):
    """Interface that all RAG pipelines must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Pipeline strategy name."""
        ...

    @abstractmethod
    def run(self, query: str, top_k: int = 5) -> PipelineResult:
        """Execute the full pipeline and return a complete result."""
        ...

    @abstractmethod
    def run_stream(self, query: str, top_k: int = 5) -> Generator[dict[str, Any], None, None]:
        """
        Execute the pipeline with streaming.
        Yields dicts with keys:
          - {"type": "token", "content": "..."} for response tokens
          - {"type": "sources", "content": [...]} for retrieved sources
          - {"type": "metrics", "content": QueryMetrics} for final metrics
        """
        ...
