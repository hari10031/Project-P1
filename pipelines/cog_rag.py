"""
COG-RAG pipeline — Chain-of-Grounding RAG with query rewriting and multi-step retrieval.
"""
import hashlib
import logging
from typing import Any, Generator

from pipelines.base import BasePipeline, PipelineResult
from retrievers.base import BaseRetriever
from llms.base import BaseLLM
from utils.metrics import MetricsTracker

logger = logging.getLogger(__name__)


REWRITE_PROMPT = """Rewrite the following user query to be more specific and detailed for document retrieval.
Generate 2-3 alternative search queries that capture different aspects of the question.
Return ONLY the rewritten queries, one per line, no numbering or bullets.

Original query: {query}

Rewritten queries:"""

COG_SYSTEM_PROMPT = """You are a knowledgeable AI assistant using a Chain-of-Grounding approach.
You have been provided context from multiple retrieval steps.

IMPORTANT RULES:
- Base your answer strictly on the information in the context below.
- Synthesize information carefully across sources and cross-reference them.
- If the context contains tabular or structured data (e.g., rows with columns separated by " | "), treat each entry as a data record and extract the relevant fields.
- Include specific details, names, numbers, and facts from the context.
- If sources conflict, mention the discrepancy.
- Only say you don't have enough information if the context truly contains nothing related to the question.

Context from multi-step retrieval:
{context}
"""


class COGRAGPipeline(BasePipeline):
    """
    Chain-of-Grounding RAG:
    1. Rewrite the query into multiple sub-queries
    2. Retrieve documents for each sub-query
    3. Deduplicate and merge results
    4. Generate a grounded response
    """

    def __init__(self, retriever: BaseRetriever, llm: BaseLLM, **kwargs):
        self._retriever = retriever
        self._llm = llm

    @property
    def name(self) -> str:
        return "COG-RAG"

    def run(self, query: str, top_k: int = 5) -> PipelineResult:
        tracker = MetricsTracker()

        # Step 1: Query rewriting
        with tracker.track("query_rewriting"):
            sub_queries = self._rewrite_query(query)

        tracker.set_extra("sub_queries", sub_queries)

        # Step 2: Multi-step retrieval
        with tracker.track("retrieval"):
            all_sources = []
            seen_keys = set()
            for sub_q in sub_queries:
                results = self._retriever.retrieve(sub_q, top_k=top_k)
                for r in results:
                    # Use chunk_id if available, otherwise hash full text
                    dedup_key = r.chunk_id if r.chunk_id else hashlib.sha256(r.text.encode()).hexdigest()[:16]
                    if dedup_key not in seen_keys:
                        seen_keys.add(dedup_key)
                        r.metadata["sub_query"] = sub_q
                        all_sources.append(r)

            # Sort by score and take top_k
            all_sources.sort(key=lambda x: x.score, reverse=True)
            sources = all_sources[:top_k]

        # Step 3: Generate response
        context = self._build_context(sources, sub_queries)
        system_prompt = COG_SYSTEM_PROMPT.format(context=context)

        with tracker.track("generation"):
            response = self._llm.generate(query, system_prompt=system_prompt)

        metrics = tracker.build_metrics(
            num_docs=len(sources),
            response_length=len(response),
            strategy=self.name,
            llm_provider=self._llm.provider_name,
            top_k=top_k,
        )

        return PipelineResult(
            response=response,
            sources=sources,
            metrics=metrics,
            extra={"sub_queries": sub_queries},
        )

    def run_stream(self, query: str, top_k: int = 5) -> Generator[dict[str, Any], None, None]:
        tracker = MetricsTracker()

        # Step 1: Query rewriting
        with tracker.track("query_rewriting"):
            sub_queries = self._rewrite_query(query)

        tracker.set_extra("sub_queries", sub_queries)

        # Step 2: Multi-step retrieval
        with tracker.track("retrieval"):
            all_sources = []
            seen_keys = set()
            for sub_q in sub_queries:
                results = self._retriever.retrieve(sub_q, top_k=top_k)
                for r in results:
                    # Use chunk_id if available, otherwise hash full text
                    dedup_key = r.chunk_id if r.chunk_id else hashlib.sha256(r.text.encode()).hexdigest()[:16]
                    if dedup_key not in seen_keys:
                        seen_keys.add(dedup_key)
                        r.metadata["sub_query"] = sub_q
                        all_sources.append(r)

            all_sources.sort(key=lambda x: x.score, reverse=True)
            sources = all_sources[:top_k]

        yield {"type": "sources", "content": sources}
        yield {"type": "info", "content": f"🔄 Query rewritten into {len(sub_queries)} sub-queries: {sub_queries}"}

        # Step 3: Streaming generation
        context = self._build_context(sources, sub_queries)
        system_prompt = COG_SYSTEM_PROMPT.format(context=context)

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
        metrics.extra["sub_queries"] = sub_queries
        yield {"type": "metrics", "content": metrics}

    def _rewrite_query(self, query: str) -> list[str]:
        """Use the LLM to rewrite the query into multiple sub-queries."""
        try:
            prompt = REWRITE_PROMPT.format(query=query)
            response = self._llm.generate(prompt, system_prompt="You are a query rewriting assistant.")
            sub_queries = [q.strip() for q in response.strip().split("\n") if q.strip()]
            # Always include original query
            if query not in sub_queries:
                sub_queries.insert(0, query)
            return sub_queries[:4]  # Max 4 sub-queries
        except Exception as e:
            logger.warning(
                f"COG-RAG query rewriting failed: {e}. Falling back to original query."
            )
            return [query]  # Fallback to original

    @staticmethod
    def _build_context(sources, sub_queries) -> str:
        if not sources:
            return "No relevant documents found."  
        parts = [f"Sub-queries used: {', '.join(sub_queries)}\n"]
        for i, src in enumerate(sources, 1):
            sub_q = src.metadata.get("sub_query", "original")
            parts.append(
                f"[Source {i}] (score: {src.score:.4f}, file: {src.source_file}, matched query: '{sub_q}')\n{src.text}\n"
            )
        return "\n".join(parts)
