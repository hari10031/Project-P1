"""
Chat interface for the RAG Playground.
"""
import streamlit as st
from typing import Any

from pipelines.base import BasePipeline
from ui.components import render_metrics_card, render_sources_panel
from utils.metrics import QueryMetrics


def init_chat_state():
    """Initialize chat session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_metrics" not in st.session_state:
        st.session_state.current_metrics = None
    if "current_sources" not in st.session_state:
        st.session_state.current_sources = []


def render_chat(pipeline: BasePipeline, top_k: int = 5, logger=None, session_config: dict | None = None):
    """Render the streaming chat interface."""
    init_chat_state()
    config = session_config or {}

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])

            # Show metrics and sources for assistant messages
            if msg["role"] == "assistant" and "metrics" in msg:
                metrics = msg["metrics"]
                if metrics:
                    render_metrics_card(metrics)
            if msg["role"] == "assistant" and "sources" in msg:
                render_sources_panel(msg["sources"])

    # New query input
    if query := st.chat_input("Ask a question about your documents...", key="chat_input"):
        _handle_query(query, pipeline, top_k, logger, config)


def _handle_query(query: str, pipeline: BasePipeline, top_k: int, logger, config: dict):
    """Process a new user query."""
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(query)

    # Stream assistant response
    with st.chat_message("assistant", avatar="🤖"):
        response_placeholder = st.empty()
        full_response = ""
        sources = []
        metrics = None
        info_messages = []

        try:
            for event in pipeline.run_stream(query, top_k=top_k):
                if event["type"] == "token":
                    full_response += event["content"]
                    response_placeholder.markdown(full_response + "▌")
                elif event["type"] == "sources":
                    sources = event["content"]
                elif event["type"] == "metrics":
                    metrics = event["content"]
                elif event["type"] == "info":
                    info_messages.append(event["content"])

            # Final render
            response_placeholder.markdown(full_response)

            # Show info messages (e.g., sub-queries for COG-RAG)
            for info in info_messages:
                st.info(info)

            # Show metrics
            if metrics:
                render_metrics_card(metrics)
                st.session_state.current_metrics = metrics

            # Show sources
            render_sources_panel(sources)
            st.session_state.current_sources = sources

        except Exception as e:
            full_response = f"❌ Error: {str(e)}"
            response_placeholder.markdown(full_response)

        # Store in chat history
        msg_data = {
            "role": "assistant",
            "content": full_response,
        }
        if metrics:
            msg_data["metrics"] = metrics
        if sources:
            msg_data["sources"] = sources
        st.session_state.messages.append(msg_data)

        # Log the query
        if logger and metrics:
            try:
                logger.log_query(
                    query=query,
                    response=full_response,
                    strategy=config.get("strategy", ""),
                    llm_provider=config.get("llm_choice", ""),
                    embedding_model=config.get("embedding_choice", ""),
                    retrieval_time_ms=metrics.retrieval_time_ms,
                    generation_time_ms=metrics.generation_time_ms,
                    total_time_ms=metrics.total_time_ms,
                    num_retrieved_docs=metrics.num_retrieved_docs,
                    top_k=top_k,
                    session_id=config.get("session_id", ""),
                    sources=[s.to_dict() for s in sources] if sources else [],
                )
            except Exception:
                pass
