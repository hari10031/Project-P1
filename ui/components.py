"""
Reusable UI components for the RAG Playground.
"""
import html
import streamlit as st
from utils.metrics import QueryMetrics


def render_metrics_card(metrics: QueryMetrics, key_suffix: str = ""):
    """Render a performance metrics card."""
    cols = st.columns(4)

    with cols[0]:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">⚡ Retrieval</div>
                <div class="metric-value">{metrics.retrieval_time_ms:.0f}ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cols[1]:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">🧠 Generation</div>
                <div class="metric-value">{metrics.generation_time_ms:.0f}ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cols[2]:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">⏱️ Total</div>
                <div class="metric-value">{metrics.total_time_ms:.0f}ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cols[3]:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">📄 Sources</div>
                <div class="metric-value">{metrics.num_retrieved_docs}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sources_panel(sources, key_suffix: str = ""):
    """Render the retrieved sources in expandable sections."""
    if not sources:
        st.info("No sources retrieved.")
        return

    with st.expander(f"📚 Retrieved Sources ({len(sources)})", expanded=False):
        for i, src in enumerate(sources):
            score_display = f"{src.score:.4f}"
            # Escape user-supplied content to prevent XSS
            file_display = html.escape(src.source_file or "Unknown")
            chunk_display = html.escape(src.chunk_id or f"chunk_{i}")
            text_display = html.escape(src.text[:500]) + ("..." if len(src.text) > 500 else "")

            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-header">
                        <span class="source-badge">Source {i+1}</span>
                        <span class="source-score">Score: {score_display}</span>
                        <span class="source-file">📁 {file_display}</span>
                        <span class="source-chunk">🔖 {chunk_display}</span>
                    </div>
                    <div class="source-text">{text_display}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Show extra metadata
            extra_meta = {k: v for k, v in src.metadata.items()
                         if k not in ("chunk_id", "source_file")}
            if extra_meta:
                st.caption(f"Metadata: {extra_meta}")


def render_status_badge(text: str, color: str = "green"):
    """Render a colored status badge."""
    # Escape user-supplied text to prevent XSS
    safe_text = html.escape(text)
    st.markdown(
        f'<span style="background: {color}; color: white; padding: 2px 10px; border-radius: 12px; font-size: 0.8em;">{safe_text}</span>',
        unsafe_allow_html=True,
    )
