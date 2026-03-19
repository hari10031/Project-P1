"""
RAG Playground + Evaluation Lab
================================
Main Streamlit application entry point.

Run with:
    streamlit run app.py
Or:
    python -m streamlit run app.py
"""
import uuid
import streamlit as st

from config import RAG_STRATEGIES
from ui.sidebar import render_sidebar
from ui.chat import render_chat
from ui.comparison import render_comparison, render_batch_comparison
from utils.logger import QueryLogger

# ─── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Lab — Playground & Evaluation",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }

    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Hero header */
    .hero-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .hero-header h1 {
        background: linear-gradient(135deg, #7C3AED, #3B82F6, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .hero-header p {
        color: #94A3B8;
        font-size: 1.05rem;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.12), rgba(59, 130, 246, 0.08));
        border: 1px solid rgba(124, 58, 237, 0.25);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        border-color: rgba(124, 58, 237, 0.5);
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(124, 58, 237, 0.15);
    }
    .metric-label {
        color: #94A3B8;
        font-size: 0.75rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        color: #E2E8F0;
        font-size: 1.4rem;
        font-weight: 700;
        margin-top: 0.2rem;
    }

    /* Source cards */
    .source-card {
        background: rgba(30, 30, 50, 0.6);
        border: 1px solid rgba(124, 58, 237, 0.15);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        transition: border-color 0.3s ease;
    }
    .source-card:hover {
        border-color: rgba(124, 58, 237, 0.4);
    }
    .source-header {
        display: flex;
        gap: 0.6rem;
        align-items: center;
        flex-wrap: wrap;
        margin-bottom: 0.4rem;
    }
    .source-badge {
        background: linear-gradient(135deg, #7C3AED, #3B82F6);
        color: white;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .source-score {
        color: #06B6D4;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .source-file, .source-chunk {
        color: #64748B;
        font-size: 0.72rem;
    }
    .source-text {
        color: #CBD5E1;
        font-size: 0.85rem;
        line-height: 1.5;
        margin-top: 0.3rem;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 500;
    }

    /* Chat input */
    .stChatInput > div {
        border-color: rgba(124, 58, 237, 0.3) !important;
    }
    .stChatInput > div:focus-within {
        border-color: rgba(124, 58, 237, 0.7) !important;
        box-shadow: 0 0 0 2px rgba(124, 58, 237, 0.15) !important;
    }

    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #7C3AED, #3B82F6, #06B6D4);
    }

    /* Buttons */
    .stButton > button {
        border: 1px solid rgba(124, 58, 237, 0.3);
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        border-color: #7C3AED;
        box-shadow: 0 0 15px rgba(124, 58, 237, 0.2);
    }

    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 600;
        color: #E2E8F0;
    }

    /* Sidebar enhancements */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F0F1A, #1A1A2E);
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0F0F1A; }
    ::-webkit-scrollbar-thumb { background: #7C3AED44; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #7C3AED88; }

    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .metric-card, .source-card {
        animation: fadeIn 0.4s ease-out;
    }
</style>
""", unsafe_allow_html=True)


# ─── Session State Initialization ────────────────────────────────────────────
def init_session():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    if "logger" not in st.session_state:
        st.session_state.logger = QueryLogger()
    if "initialized" not in st.session_state:
        st.session_state.initialized = False
    if "dummy_loaded" not in st.session_state:
        st.session_state.dummy_loaded = False


init_session()


# ─── Sidebar ─────────────────────────────────────────────────────────────────
sidebar_config = render_sidebar()


# ─── Initialize Components ──────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model...")
def get_cached_embedding(name: str):
    from embeddings import get_embedding_model
    return get_embedding_model(name)


@st.cache_resource(show_spinner="Initializing retrievers...")
def get_cached_retrievers(_embedding_model, embedding_name: str):
    import re
    from retrievers.dense_retriever import DenseRetriever
    from retrievers.sparse_retriever import SparseRetriever
    from retrievers.hybrid_retriever import HybridRetriever

    # ChromaDB only allows [a-zA-Z0-9.-], must start/end with alphanumeric
    safe_name = re.sub(r"[^a-zA-Z0-9]", "-", embedding_name).strip("-").lower()

    dense = DenseRetriever(
        embedding_model=_embedding_model,
        collection_name=f"rag-{safe_name}",
    )
    sparse = SparseRetriever(
        index_name=f"bm25-{safe_name}",
    )
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
    return dense, sparse, hybrid


def get_llm_client(name: str):
    from llms import get_llm
    return get_llm(name)


def build_pipeline(strategy, dense_retriever, sparse_retriever, hybrid_retriever, llm_client):
    """Build a pipeline for the given strategy."""
    from pipelines.standard_rag import StandardRAGPipeline
    from pipelines.hybrid_rag import HybridRAGPipeline
    from pipelines.cog_rag import COGRAGPipeline

    if strategy == "Standard RAG":
        return StandardRAGPipeline(retriever=dense_retriever, llm=llm_client)
    elif strategy == "Hybrid RAG":
        return HybridRAGPipeline(retriever=hybrid_retriever, llm=llm_client)
    elif strategy == "COG-RAG":
        return COGRAGPipeline(retriever=hybrid_retriever, llm=llm_client)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# ─── Load Components ────────────────────────────────────────────────────────
try:
    embedding_model = get_cached_embedding(sidebar_config["embedding_choice"])
    dense_retriever, sparse_retriever, hybrid_retriever = get_cached_retrievers(
        embedding_model, sidebar_config["embedding_choice"]
    )
    llm_client = get_llm_client(sidebar_config["llm_choice"])

    # Build the selected pipeline
    pipeline = build_pipeline(
        sidebar_config["strategy"],
        dense_retriever, sparse_retriever, hybrid_retriever, llm_client,
    )

    components_ready = True
except Exception as e:
    components_ready = False
    st.error(f"⚠️ Component initialization error: {e}")


# ─── Ingestion ──────────────────────────────────────────────────────────────
if components_ready:
    from ingestion.processor import IngestionProcessor

    if "processor" not in st.session_state:
        st.session_state.processor = IngestionProcessor(
            embedding_model=embedding_model,
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
        )
    processor = st.session_state.processor

    # Handle file uploads
    uploaded_files = sidebar_config.get("uploaded_files", [])
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_key = f"ingested_{uploaded_file.name}_{uploaded_file.size}"
            if file_key not in st.session_state:
                with st.sidebar:
                    progress = st.progress(0, text=f"Ingesting {uploaded_file.name}...")
                    result = processor.ingest_uploaded_file(
                        uploaded_file,
                        progress_callback=lambda p, t: progress.progress(p, text=t),
                    )
                    progress.empty()
                    if result["status"] == "success":
                        st.sidebar.success(
                            f"✅ {uploaded_file.name}: {result['new_chunks']} chunks indexed"
                        )
                    else:
                        st.sidebar.info(f"ℹ️ {uploaded_file.name}: {result['status']}")
                    st.session_state[file_key] = True

        st.session_state.ingestion_stats = processor.get_stats()


# ─── Main Content ────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-header">
        <h1>🔬 RAG Playground</h1>
        <p>Experiment with retrieval strategies • Benchmark performance • Compare results</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if components_ready:
    # Show active config
    config_cols = st.columns(4)
    with config_cols[0]:
        st.markdown(f"🎯 **Strategy:** `{sidebar_config['strategy']}`")
    with config_cols[1]:
        st.markdown(f"🤖 **LLM:** `{sidebar_config['llm_choice']}`")
    with config_cols[2]:
        st.markdown(f"📊 **Embeddings:** `{sidebar_config['embedding_choice']}`")
    with config_cols[3]:
        st.markdown(f"📄 **Top-K:** `{sidebar_config['top_k']}`")

    st.markdown("---")

    # ── Mode: Comparison or Single Chat ──────────────────────────────────
    if sidebar_config["comparison_mode"]:
        # Build all pipelines for comparison
        all_pipelines = {}
        for strat in RAG_STRATEGIES:
            try:
                all_pipelines[strat] = build_pipeline(
                    strat, dense_retriever, sparse_retriever, hybrid_retriever, llm_client
                )
            except Exception as e:
                st.warning(f"Could not build {strat}: {e}")

        if sidebar_config["batch_mode"] and sidebar_config["batch_queries"]:
            # ── Batch comparison ──
            render_batch_comparison(
                pipelines=all_pipelines,
                queries=sidebar_config["batch_queries"],
                top_k=sidebar_config["top_k"],
                logger=st.session_state.logger,
                config={**sidebar_config, "session_id": st.session_state.session_id},
            )
        else:
            # ── Single query comparison ──
            comparison_query = st.text_input(
                "🔍 Enter a query to compare across all strategies:",
                key="comparison_query_input",
                placeholder="e.g., What is RAG and how does it work?",
            )
            if st.button("🚀 Run Comparison", key="run_comparison_btn", type="primary"):
                if comparison_query:
                    render_comparison(
                        pipelines=all_pipelines,
                        query=comparison_query,
                        top_k=sidebar_config["top_k"],
                        logger=st.session_state.logger,
                        config={
                            **sidebar_config,
                            "session_id": st.session_state.session_id,
                        },
                    )
                else:
                    st.warning("Please enter a query to compare.")
    else:
        # ── Single strategy chat mode ──
        render_chat(
            pipeline=pipeline,
            top_k=sidebar_config["top_k"],
            logger=st.session_state.logger,
            session_config={**sidebar_config, "session_id": st.session_state.session_id},
        )

    # ── Download Logs ────────────────────────────────────────────────────
    if st.session_state.get("download_json"):
        data = st.session_state.logger.get_logs_as_json()
        st.download_button(
            "💾 Download JSON Logs",
            data=data,
            file_name="rag_query_logs.json",
            mime="application/json",
            key="json_download",
        )
        st.session_state.download_json = False

    if st.session_state.get("download_csv"):
        data = st.session_state.logger.get_logs_as_csv_bytes()
        st.download_button(
            "💾 Download CSV Logs",
            data=data,
            file_name="rag_query_logs.csv",
            mime="text/csv",
            key="csv_download",
        )
        st.session_state.download_csv = False

else:
    st.markdown(
        """
        <div style="text-align: center; padding: 4rem 2rem;">
            <h2 style="color: #64748B;">⚠️ Setup Required</h2>
            <p style="color: #94A3B8;">
                Please ensure your LLM provider is configured and accessible.<br>
                Check the sidebar for configuration options.
            </p>
            <p style="color: #64748B; font-size: 0.9rem; margin-top: 1rem;">
                <strong>Quick start:</strong> Install & run
                <a href="https://ollama.com" target="_blank" style="color: #7C3AED;">Ollama</a>,
                then pull a model: <code>ollama pull llama3.2</code>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align: center; padding: 2rem 0 1rem 0; color: #475569; font-size: 0.8rem;">
        RAG Lab v1.0 • Built with Streamlit • Session: {session_id}
    </div>
    """.format(session_id=st.session_state.get("session_id", "N/A")),
    unsafe_allow_html=True,
)
