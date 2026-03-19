"""
Sidebar controls for the RAG Playground.
"""
import shutil
import streamlit as st
from config import RAG_STRATEGIES, EMBEDDING_MODELS, LLM_PROVIDERS, DEFAULT_STRATEGY, DEFAULT_LLM, DEFAULT_EMBEDDING, DEFAULT_TOP_K
from config import CHROMA_DIR, BM25_DIR, CACHE_DIR


def _reset_knowledge_base():
    """Clear all indexed data, cached hashes, and session ingestion keys."""
    # Clear Streamlit's cached resources (embedding models, retrievers)
    st.cache_resource.clear()

    # Clear ChromaDB
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    # Clear BM25 indexes
    if BM25_DIR.exists():
        shutil.rmtree(BM25_DIR, ignore_errors=True)
    BM25_DIR.mkdir(parents=True, exist_ok=True)

    # Clear cached ingestion hashes
    hash_file = CACHE_DIR / "ingested_hashes.json"
    if hash_file.exists():
        hash_file.unlink()

    # Clear all session state keys related to ingestion
    keys_to_remove = [k for k in st.session_state if k.startswith("ingested_")]
    for k in keys_to_remove:
        del st.session_state[k]

    # Clear processor and stats so they get re-created
    for key in ["processor", "ingestion_stats", "dummy_loaded"]:
        if key in st.session_state:
            del st.session_state[key]
    if "messages" in st.session_state:
        st.session_state.messages = []

    st.sidebar.success("✅ Knowledge base cleared! Re-upload your files.")


def render_sidebar():
    """Render the complete sidebar and return selected configuration."""
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align: center; padding: 1rem 0;">
                <h1 style="background: linear-gradient(135deg, #7C3AED, #3B82F6, #06B6D4); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.8rem; margin: 0;">
                    🔬 RAG Lab
                </h1>
                <p style="color: #94A3B8; font-size: 0.85rem; margin-top: 0.3rem;">
                    Experiment • Benchmark • Compare
                </p>
            </div>
            <hr style="border-color: #2D2D44; margin: 0.5rem 0 1rem 0;">
            """,
            unsafe_allow_html=True,
        )

        # ── File Upload ──────────────────────────────────────────────────
        st.markdown("### 📁 Data Ingestion")
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["txt", "csv", "xlsx", "xls", "pdf"],
            accept_multiple_files=True,
            key="file_uploader",
            help="Upload TXT, CSV, Excel, or PDF files to build the knowledge base.",
        )

        # ── Strategy Selection ───────────────────────────────────────────
        st.markdown("### 🎯 RAG Strategy")
        strategy = st.selectbox(
            "Pipeline",
            options=RAG_STRATEGIES,
            index=RAG_STRATEGIES.index(DEFAULT_STRATEGY),
            key="strategy_select",
            help="Choose the RAG pipeline strategy.",
        )

        # Strategy description
        strategy_info = {
            "Standard RAG": "Dense vector retrieval → LLM generation",
            "Hybrid RAG": "Dense + BM25 with score fusion → LLM generation",
            "COG-RAG": "Query rewriting → Multi-step retrieval → Grounded generation",
        }
        st.caption(strategy_info.get(strategy, ""))

        # ── LLM Selection ────────────────────────────────────────────────
        st.markdown("### 🤖 LLM Provider")
        llm_names = list(LLM_PROVIDERS.keys())
        llm_choice = st.selectbox(
            "Model",
            options=llm_names,
            index=llm_names.index(DEFAULT_LLM) if DEFAULT_LLM in llm_names else 0,
            key="llm_select",
        )

        # ── Embedding Selection ──────────────────────────────────────────
        st.markdown("### 📊 Embedding Model")
        emb_names = list(EMBEDDING_MODELS.keys())
        embedding_choice = st.selectbox(
            "Embeddings",
            options=emb_names,
            index=emb_names.index(DEFAULT_EMBEDDING) if DEFAULT_EMBEDDING in emb_names else 0,
            key="embedding_select",
        )

        # ── Retrieval Settings ──────────────────────────────────────────
        st.markdown("### ⚙️ Retrieval Settings")
        top_k = st.slider("Top-K documents", min_value=1, max_value=20, value=DEFAULT_TOP_K, key="top_k_slider")

        # ── Comparison Mode ─────────────────────────────────────────────
        st.markdown("### 📈 Comparison Mode")
        comparison_mode = st.toggle("Enable Strategy Comparison", key="comparison_toggle",
                                     help="Run the same query across all strategies and compare results.")

        batch_mode = False
        batch_queries = []
        if comparison_mode:
            batch_mode = st.toggle("Batch Query Mode", key="batch_toggle",
                                    help="Run multiple queries for evaluation.")
            if batch_mode:
                batch_text = st.text_area(
                    "Batch queries (one per line)",
                    height=100,
                    key="batch_queries",
                    placeholder="What is machine learning?\nExplain neural networks.\nHow does RAG work?",
                )
                batch_queries = [q.strip() for q in batch_text.strip().split("\n") if q.strip()]

        # ── Data Stats ──────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Knowledge Base")
        if "ingestion_stats" in st.session_state:
            stats = st.session_state.ingestion_stats
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Vector Docs", stats.get("dense_count", 0))
            with col2:
                st.metric("BM25 Docs", stats.get("sparse_count", 0))
        else:
            st.caption("No data ingested yet. Upload a file above.")

        # Reset button to clear all indexes and allow re-ingestion
        if st.button("🗑️ Reset Knowledge Base", key="reset_kb_btn", use_container_width=True,
                      help="Clear all indexed data and cached hashes so you can re-upload files."):
            _reset_knowledge_base()
            st.rerun()

        # ── Download Logs ───────────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📥 Logs")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("📋 JSON", key="download_json_btn", use_container_width=True):
                st.session_state.download_json = True
        with col_b:
            if st.button("📊 CSV", key="download_csv_btn", use_container_width=True):
                st.session_state.download_csv = True

    return {
        "uploaded_files": uploaded_files,
        "strategy": strategy,
        "llm_choice": llm_choice,
        "embedding_choice": embedding_choice,
        "top_k": top_k,
        "comparison_mode": comparison_mode,
        "batch_mode": batch_mode,
        "batch_queries": batch_queries,
    }
