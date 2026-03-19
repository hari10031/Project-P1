"""
Performance metrics tracking for RAG operations.
"""
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QueryMetrics:
    """Metrics collected for a single query execution."""
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    total_time_ms: float = 0.0
    num_retrieved_docs: int = 0
    response_length: int = 0
    strategy: str = ""
    llm_provider: str = ""
    embedding_model: str = ""
    top_k: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class MetricsTracker:
    """
    Context-manager-based metrics tracker.
    Usage:
        tracker = MetricsTracker()
        with tracker.track("retrieval"):
            # ... retrieval code ...
        with tracker.track("generation"):
            # ... generation code ...
        metrics = tracker.get_metrics()
    """

    def __init__(self):
        self._timings: dict[str, float] = {}
        self._start_times: dict[str, float] = {}
        self._extras: dict[str, Any] = {}

    class _TimingContext:
        def __init__(self, tracker: "MetricsTracker", label: str):
            self.tracker = tracker
            self.label = label

        def __enter__(self):
            self.tracker._start_times[self.label] = time.perf_counter()
            return self

        def __exit__(self, *args):
            elapsed = (time.perf_counter() - self.tracker._start_times[self.label]) * 1000
            self.tracker._timings[self.label] = elapsed

    def track(self, label: str):
        """Returns a context manager that tracks time for the given label."""
        return self._TimingContext(self, label)

    def set_extra(self, key: str, value: Any):
        self._extras[key] = value

    def get_timing(self, label: str) -> float:
        return self._timings.get(label, 0.0)

    def build_metrics(
        self,
        num_docs: int = 0,
        response_length: int = 0,
        strategy: str = "",
        llm_provider: str = "",
        embedding_model: str = "",
        top_k: int = 0,
    ) -> QueryMetrics:
        retrieval_ms = self._timings.get("retrieval", 0.0)
        generation_ms = self._timings.get("generation", 0.0)
        total_ms = sum(self._timings.values())

        return QueryMetrics(
            retrieval_time_ms=round(retrieval_ms, 2),
            generation_time_ms=round(generation_ms, 2),
            total_time_ms=round(total_ms, 2),
            num_retrieved_docs=num_docs,
            response_length=response_length,
            strategy=strategy,
            llm_provider=llm_provider,
            embedding_model=embedding_model,
            top_k=top_k,
            extra={**self._extras},
        )
