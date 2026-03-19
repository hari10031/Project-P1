from pipelines.base import BasePipeline, PipelineResult
from pipelines.standard_rag import StandardRAGPipeline
from pipelines.hybrid_rag import HybridRAGPipeline
from pipelines.cog_rag import COGRAGPipeline


def get_pipeline(name: str, **kwargs) -> BasePipeline:
    """Factory to instantiate a pipeline by strategy name."""
    if name == "Standard RAG":
        return StandardRAGPipeline(**kwargs)
    elif name == "Hybrid RAG":
        return HybridRAGPipeline(**kwargs)
    elif name == "COG-RAG":
        return COGRAGPipeline(**kwargs)
    else:
        raise ValueError(f"Unknown pipeline: {name}")
