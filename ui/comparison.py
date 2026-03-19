"""
Strategy comparison view with visual analytics.
"""
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pipelines.base import BasePipeline, PipelineResult
from ui.components import render_metrics_card, render_sources_panel
from utils.metrics import QueryMetrics


# Color palette for strategies
STRATEGY_COLORS = {
    "Standard RAG": "#7C3AED",
    "Hybrid RAG": "#3B82F6",
    "COG-RAG": "#06B6D4",
}


def render_comparison(
    pipelines: dict[str, BasePipeline],
    query: str,
    top_k: int = 5,
    logger=None,
    config: dict | None = None,
):
    """
    Run the same query across multiple strategies and display comparison.
    """
    config = config or {}

    if not query:
        st.info("Enter a query to compare strategies.")
        return

    st.markdown(f"### 🔍 Comparing strategies for: *\"{query}\"*")

    results: dict[str, PipelineResult] = {}
    progress = st.progress(0, text="Running strategies...")

    total = len(pipelines)
    for i, (name, pipeline) in enumerate(pipelines.items()):
        progress.progress((i) / total, text=f"Running {name}...")
        try:
            result = pipeline.run(query, top_k=top_k)
            results[name] = result
        except Exception as e:
            results[name] = PipelineResult(
                response=f"❌ Error: {str(e)}",
                sources=[],
                metrics=QueryMetrics(strategy=name),
            )

        # Log each result
        if logger and results[name].metrics:
            m = results[name].metrics
            try:
                logger.log_query(
                    query=query,
                    response=results[name].response,
                    strategy=name,
                    llm_provider=config.get("llm_choice", ""),
                    embedding_model=config.get("embedding_choice", ""),
                    retrieval_time_ms=m.retrieval_time_ms,
                    generation_time_ms=m.generation_time_ms,
                    total_time_ms=m.total_time_ms,
                    num_retrieved_docs=m.num_retrieved_docs,
                    top_k=top_k,
                    session_id=config.get("session_id", ""),
                    sources=[s.to_dict() for s in results[name].sources],
                )
            except Exception:
                pass

    progress.progress(1.0, text="Done!")
    progress.empty()

    # ── Performance Charts ─────────────────────────────────────────────
    _render_performance_charts(results)

    # ── Side-by-Side Responses ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📝 Response Comparison")

    cols = st.columns(len(results))
    for col, (name, result) in zip(cols, results.items()):
        with col:
            color = STRATEGY_COLORS.get(name, "#6B7280")
            st.markdown(
                f'<div style="background: {color}22; border-left: 3px solid {color}; padding: 0.5rem 1rem; border-radius: 0 8px 8px 0; margin-bottom: 0.5rem;">'
                f'<strong style="color: {color};">{name}</strong></div>',
                unsafe_allow_html=True,
            )
            st.markdown(result.response)
            if result.metrics:
                render_metrics_card(result.metrics, key_suffix=f"_{name}")
            render_sources_panel(result.sources, key_suffix=f"_{name}")


def render_batch_comparison(
    pipelines: dict[str, BasePipeline],
    queries: list[str],
    top_k: int = 5,
    logger=None,
    config: dict | None = None,
):
    """Run batch queries across all strategies and show aggregated comparison."""
    config = config or {}

    if not queries:
        st.info("Enter batch queries in the sidebar to compare.")
        return

    st.markdown(f"### 📊 Batch Comparison ({len(queries)} queries × {len(pipelines)} strategies)")

    all_results: dict[str, list[PipelineResult]] = {name: [] for name in pipelines}
    total_ops = len(queries) * len(pipelines)
    progress = st.progress(0, text="Running batch...")

    op_count = 0
    for query in queries:
        for name, pipeline in pipelines.items():
            progress.progress(op_count / total_ops, text=f"{name}: \"{query[:40]}...\"")
            try:
                result = pipeline.run(query, top_k=top_k)
                all_results[name].append(result)
            except Exception as e:
                all_results[name].append(PipelineResult(
                    response=f"Error: {e}",
                    metrics=QueryMetrics(strategy=name),
                ))

            if logger and all_results[name][-1].metrics:
                m = all_results[name][-1].metrics
                try:
                    logger.log_query(
                        query=query, response=all_results[name][-1].response,
                        strategy=name, llm_provider=config.get("llm_choice", ""),
                        embedding_model=config.get("embedding_choice", ""),
                        retrieval_time_ms=m.retrieval_time_ms,
                        generation_time_ms=m.generation_time_ms,
                        total_time_ms=m.total_time_ms,
                        num_retrieved_docs=m.num_retrieved_docs,
                        top_k=top_k, session_id=config.get("session_id", ""),
                    )
                except Exception:
                    pass

            op_count += 1

    progress.progress(1.0, text="Done!")
    progress.empty()

    # Aggregate metrics
    agg_metrics = {}
    for name, results_list in all_results.items():
        metrics_list = [r.metrics for r in results_list if r.metrics]
        if metrics_list:
            agg_metrics[name] = {
                "avg_retrieval": sum(m.retrieval_time_ms for m in metrics_list) / len(metrics_list),
                "avg_generation": sum(m.generation_time_ms for m in metrics_list) / len(metrics_list),
                "avg_total": sum(m.total_time_ms for m in metrics_list) / len(metrics_list),
                "avg_docs": sum(m.num_retrieved_docs for m in metrics_list) / len(metrics_list),
                "avg_response_len": sum(m.response_length for m in metrics_list) / len(metrics_list),
            }

    if agg_metrics:
        _render_batch_charts(agg_metrics)

    # Per-query details in expander
    for i, query in enumerate(queries):
        with st.expander(f"Query {i+1}: \"{query[:60]}...\"" if len(query) > 60 else f"Query {i+1}: \"{query}\""):
            cols = st.columns(len(pipelines))
            for col, name in zip(cols, pipelines.keys()):
                with col:
                    if i < len(all_results[name]):
                        result = all_results[name][i]
                        st.markdown(f"**{name}**")
                        st.markdown(result.response[:500] + ("..." if len(result.response) > 500 else ""))
                        if result.metrics:
                            st.caption(f"⏱ {result.metrics.total_time_ms:.0f}ms | 📄 {result.metrics.num_retrieved_docs} docs")


def _render_performance_charts(results: dict[str, PipelineResult]):
    """Render performance comparison charts using Plotly."""
    strategies = list(results.keys())
    colors = [STRATEGY_COLORS.get(s, "#6B7280") for s in strategies]

    metrics_data = {name: r.metrics for name, r in results.items() if r.metrics}
    if not metrics_data:
        return

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("⚡ Retrieval Time (ms)", "🧠 Generation Time (ms)", "⏱️ Total Time (ms)"),
        horizontal_spacing=0.08,
    )

    names = list(metrics_data.keys())
    chart_colors = [STRATEGY_COLORS.get(n, "#6B7280") for n in names]

    # Retrieval time
    fig.add_trace(go.Bar(
        x=names,
        y=[metrics_data[n].retrieval_time_ms for n in names],
        marker_color=chart_colors,
        name="Retrieval",
        showlegend=False,
        text=[f"{metrics_data[n].retrieval_time_ms:.0f}" for n in names],
        textposition="auto",
    ), row=1, col=1)

    # Generation time
    fig.add_trace(go.Bar(
        x=names,
        y=[metrics_data[n].generation_time_ms for n in names],
        marker_color=chart_colors,
        name="Generation",
        showlegend=False,
        text=[f"{metrics_data[n].generation_time_ms:.0f}" for n in names],
        textposition="auto",
    ), row=1, col=2)

    # Total time
    fig.add_trace(go.Bar(
        x=names,
        y=[metrics_data[n].total_time_ms for n in names],
        marker_color=chart_colors,
        name="Total",
        showlegend=False,
        text=[f"{metrics_data[n].total_time_ms:.0f}" for n in names],
        textposition="auto",
    ), row=1, col=3)

    fig.update_layout(
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")

    st.plotly_chart(fig, use_container_width=True)

    # Additional metrics: response length and source count
    fig2 = make_subplots(
        rows=1, cols=2,
        subplot_titles=("📏 Response Length (chars)", "📚 Sources Retrieved"),
        horizontal_spacing=0.1,
    )

    fig2.add_trace(go.Bar(
        x=names,
        y=[metrics_data[n].response_length for n in names],
        marker_color=chart_colors,
        showlegend=False,
        text=[f"{metrics_data[n].response_length}" for n in names],
        textposition="auto",
    ), row=1, col=1)

    fig2.add_trace(go.Bar(
        x=names,
        y=[metrics_data[n].num_retrieved_docs for n in names],
        marker_color=chart_colors,
        showlegend=False,
        text=[f"{metrics_data[n].num_retrieved_docs}" for n in names],
        textposition="auto",
    ), row=1, col=2)

    fig2.update_layout(
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig2.update_yaxes(gridcolor="rgba(255,255,255,0.1)")

    st.plotly_chart(fig2, use_container_width=True)


def _render_batch_charts(agg_metrics: dict[str, dict]):
    """Render aggregated batch comparison charts."""
    strategies = list(agg_metrics.keys())
    colors = [STRATEGY_COLORS.get(s, "#6B7280") for s in strategies]

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            "⚡ Avg Retrieval (ms)",
            "🧠 Avg Generation (ms)",
            "⏱️ Avg Total (ms)",
        ),
        horizontal_spacing=0.08,
    )

    fig.add_trace(go.Bar(
        x=strategies,
        y=[agg_metrics[s]["avg_retrieval"] for s in strategies],
        marker_color=colors, showlegend=False,
        text=[f"{agg_metrics[s]['avg_retrieval']:.0f}" for s in strategies],
        textposition="auto",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=strategies,
        y=[agg_metrics[s]["avg_generation"] for s in strategies],
        marker_color=colors, showlegend=False,
        text=[f"{agg_metrics[s]['avg_generation']:.0f}" for s in strategies],
        textposition="auto",
    ), row=1, col=2)

    fig.add_trace(go.Bar(
        x=strategies,
        y=[agg_metrics[s]["avg_total"] for s in strategies],
        marker_color=colors, showlegend=False,
        text=[f"{agg_metrics[s]['avg_total']:.0f}" for s in strategies],
        textposition="auto",
    ), row=1, col=3)

    fig.update_layout(
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")

    st.plotly_chart(fig, use_container_width=True)
