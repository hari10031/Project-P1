"""
Standard RAG pipeline — dense retrieval + LLM generation.
"""
from typing import Any, Generator

from pipelines.base import BasePipeline, PipelineResult
from retrievers.dense_retriever import DenseRetriever
from llms.base import BaseLLM
from utils.metrics import MetricsTracker


RAG_SYSTEM_PROMPT = """You are a knowledgeable AI assistant that answers questions using ONLY the provided context documents below.

IMPORTANT RULES:
- Base your answer strictly on the information in the context below.
- Synthesize information from multiple source documents when relevant.
- If the context contains tabular or structured data (e.g., rows with columns separated by " | "), treat each entry as a data record and extract the relevant fields.
- Include specific details, names, numbers, and facts from the context.
- Only say you don't have enough information if the context truly contains nothing related to the question.

Context:
{context}
"""


class StandardRAGPipeline(BasePipeline):
    """Standard dense retrieval RAG pipeline."""

    def __init__(self, retriever: DenseRetriever, llm: BaseLLM, **kwargs):
        self._retriever = retriever
        self._llm = llm

    @property
    def name(self) -> str:
        return "Standard RAG"

    def run(self, query: str, top_k: int = 5) -> PipelineResult:
        tracker = MetricsTracker()

        # Retrieval
        with tracker.track("retrieval"):
            sources = self._retriever.retrieve(query, top_k=top_k)

        # Build context
        context = self._build_context(sources)
        system_prompt = RAG_SYSTEM_PROMPT.format(context=context)

        # Generation
        with tracker.track("generation"):
            response = self._llm.generate(query, system_prompt=system_prompt)

        metrics = tracker.build_metrics(
            num_docs=len(sources),
            response_length=len(response),
            strategy=self.name,
            llm_provider=self._llm.provider_name,
            top_k=top_k,
        )

        return PipelineResult(response=response, sources=sources, metrics=metrics)

    def run_stream(self, query: str, top_k: int = 5) -> Generator[dict[str, Any], None, None]:
        tracker = MetricsTracker()

        # Retrieval
        with tracker.track("retrieval"):
            sources = self._retriever.retrieve(query, top_k=top_k)

        yield {"type": "sources", "content": sources}

        # Build context
        context = self._build_context(sources)
        system_prompt = RAG_SYSTEM_PROMPT.format(context=context)

        # Streaming generation
        full_response = []
        with tracker.track("generation"):
            for token in self._llm.stream(query, system_prompt=system_prompt):
                full_response.append(token)
                yield {"type": "token", "content": token}

        response_text = "".join(full_response)
        metrics = tracker.build_metrics(
            num_docs=len(sources),
            response_length=len(response_text),
            strategy=self.name,
            llm_provider=self._llm.provider_name,
            top_k=top_k,
        )

        yield {"type": "metrics", "content": metrics}

    @staticmethod
    def _build_context(sources) -> str:
        if not sources:
            return "No relevant documents found."
        parts = []
        for i, src in enumerate(sources, 1):
            parts.append(f"[Source {i}] (score: {src.score:.4f}, file: {src.source_file})\n{src.text}\n")
        return "\n".join(parts)
