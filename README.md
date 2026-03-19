# 🔬 RAG Playground + Evaluation Lab

A production-ready, modular platform for experimenting, benchmarking, and comparing different Retrieval-Augmented Generation (RAG) strategies.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

### 🎯 Core Capabilities
- **Multi-format data ingestion** — Upload TXT, CSV, Excel, or PDF files
- **3 RAG strategies** — Standard RAG, Hybrid RAG, COG-RAG
- **3 LLM providers** — Ollama (local), Nebius API, Google Gemini
- **2 embedding models** — all-MiniLM-L6-v2 (local), Qwen/BGE (Nebius)
- **Real-time streaming** — Token-by-token response generation
- **Source attribution** — View retrieved chunks with scores and metadata

### 📊 Comparison & Benchmarking
- **Side-by-side strategy comparison** — Run the same query across all strategies
- **Visual analytics** — Plotly charts for timing, response length, source count
- **Batch evaluation** — Run multiple queries and see aggregated metrics
- **Performance tracking** — Retrieval time, generation time, total latency

### 🏗 Architecture
- **Modular design** — Plug-and-play components with abstract base classes
- **Persistent caching** — Disk-based cache for embeddings, retrieval, and LLM responses
- **Structured logging** — JSON Lines + CSV dual logging with download support
- **Incremental ingestion** — Content-hash-based deduplication (only embeds new data)

---

## 📁 Project Structure

```
RAG/
├── app.py                    # Main Streamlit entry point
├── config.py                 # Global configuration & env vars
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
├── .streamlit/
│   └── config.toml           # Streamlit dark theme
│
├── pipelines/                # RAG pipeline strategies
│   ├── __init__.py           # Pipeline factory
│   ├── base.py               # BasePipeline (ABC)
│   ├── standard_rag.py       # Dense retrieval → LLM
│   ├── hybrid_rag.py         # Dense + Sparse fusion → LLM
│   └── cog_rag.py            # Query rewriting → Multi-step retrieval → LLM
│
├── retrievers/               # Document retrieval engines
│   ├── __init__.py
│   ├── base.py               # BaseRetriever (ABC) + RetrievalResult
│   ├── dense_retriever.py    # ChromaDB vector search
│   ├── sparse_retriever.py   # BM25 keyword retrieval
│   └── hybrid_retriever.py   # Weighted score fusion
│
├── llms/                     # LLM client integrations
│   ├── __init__.py           # LLM factory
│   ├── base.py               # BaseLLM (ABC)
│   ├── ollama_client.py      # Ollama local (streaming)
│   ├── nebius_client.py      # Nebius API (SSE streaming)
│   └── gemini_client.py      # Google Gemini
│
├── embeddings/               # Embedding model wrappers
│   ├── __init__.py           # Embedding factory
│   ├── base.py               # BaseEmbedding (ABC)
│   ├── minilm_embedding.py   # all-MiniLM-L6-v2 (local)
│   └── nebius_embedding.py   # Qwen/BGE via Nebius API
│
├── ingestion/                # Data processing pipeline
│   ├── __init__.py
│   ├── loader.py             # Multi-format file loaders (TXT, CSV, Excel, PDF)
│   ├── chunker.py            # Sentence-aware text chunking with overlap
│   └── processor.py          # Ingestion orchestrator (incremental)
│
├── utils/                    # Shared utilities
│   ├── __init__.py
│   ├── cache.py              # DiskCache with TTL
│   ├── logger.py             # Thread-safe JSON Lines + CSV logging
│   └── metrics.py            # Context-manager-based performance tracking
│
├── ui/                       # Streamlit UI components
│   ├── __init__.py
│   ├── sidebar.py            # Sidebar controls (upload, config, comparison)
│   ├── chat.py               # Streaming chat interface
│   ├── comparison.py         # Plotly strategy comparison charts
│   └── components.py         # Reusable metric cards & source panels
│
├── logs/                     # Auto-created log storage
└── data/                     # Auto-created upload storage
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd RAG
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy the template and add your API keys
cp .env.example .env
```

Edit `.env` with your keys:
```env
NEBIUS_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
```

> **No API keys?** Just use Ollama (local) — no keys needed!

### 3. (Optional) Set Up Ollama for Local LLM

```bash
# Install Ollama from https://ollama.com
ollama serve              # Start the server
ollama pull llama3.2      # Download a model
```

### 4. Run the Application

```bash
# Option 1: Direct streamlit command
streamlit run app.py

# Option 2: If streamlit isn't on PATH
python -m streamlit run app.py
```

The app opens at **http://localhost:8501**.

---

## 🎮 Usage Guide

### 💬 Single Strategy Mode (Chat)
1. Select your **RAG strategy**, **LLM**, and **embedding model** in the sidebar
2. Upload documents or use the built-in sample data (auto-loaded)
3. Ask questions in the chat input
4. View streaming responses with **performance metrics** and **source attribution**

### 📈 Comparison Mode
1. Toggle **"Enable Strategy Comparison"** in the sidebar
2. Enter a query and click **"🚀 Run Comparison"**
3. See side-by-side responses across all 3 strategies
4. Review **Plotly bar charts** comparing:
   - Retrieval time
   - Generation time
   - Total latency
   - Response length
   - Sources retrieved

### 📊 Batch Evaluation
1. Enable **Comparison Mode** → toggle **Batch Query Mode**
2. Enter multiple queries (one per line) in the sidebar text area
3. Run to see **aggregated performance metrics** across all strategies and queries

### 📥 Exporting Logs
- Click **📋 JSON** or **📊 CSV** in the sidebar to download query logs
- Logs include: query, response, strategy, LLM, embeddings, all timings, sources

---

## ⚙️ Configuration Reference

Edit `config.py` to customize behavior:

| Setting | Default | Description |
|---------|---------|-------------|
| `CHUNK_SIZE` | 512 | Characters per text chunk |
| `CHUNK_OVERLAP` | 64 | Overlap between adjacent chunks |
| `DEFAULT_TOP_K` | 5 | Number of documents to retrieve |
| `HYBRID_DENSE_WEIGHT` | 0.6 | Weight for dense scores in hybrid fusion |
| `HYBRID_SPARSE_WEIGHT` | 0.4 | Weight for sparse scores in hybrid fusion |
| `CACHE_TTL_EMBEDDINGS` | 86400 | Embedding cache TTL (24h) |
| `CACHE_TTL_RETRIEVAL` | 3600 | Retrieval cache TTL (1h) |
| `CACHE_TTL_LLM` | 21600 | LLM response cache TTL (6h) |

---

## 🧩 Extending the System

### Add a New LLM Provider

1. Create `llms/my_provider.py` extending `BaseLLM`
2. Implement `generate()` and `stream()` methods
3. Add config entry in `config.py` → `LLM_PROVIDERS`
4. Register in `llms/__init__.py` → `get_llm()`

### Add a New Embedding Model

1. Create `embeddings/my_model.py` extending `BaseEmbedding`
2. Implement `embed_texts()` and `dimension` property
3. Add config entry in `config.py` → `EMBEDDING_MODELS`
4. Register in `embeddings/__init__.py` → `get_embedding_model()`

### Add a New RAG Strategy

1. Create `pipelines/my_pipeline.py` extending `BasePipeline`
2. Implement `run()` and `run_stream()` methods
3. Add to `config.py` → `RAG_STRATEGIES` list
4. Register in `pipelines/__init__.py` → `get_pipeline()`

---

## 📋 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | Streamlit 1.30+ |
| **Vector DB** | ChromaDB (persistent) |
| **Sparse Search** | BM25 via rank-bm25 |
| **Embeddings** | sentence-transformers |
| **Visualization** | Plotly |
| **Caching** | diskcache |
| **PDF Parsing** | PyPDF2 |
| **Data Processing** | pandas + openpyxl |

---

## 🔧 Troubleshooting

| Issue | Fix |
|-------|-----|
| `streamlit: command not found` | Use `python -m streamlit run app.py` |
| `Ollama connection refused` | Run `ollama serve` in a separate terminal |
| `NEBIUS_API_KEY not set` | Add key to `.env` file or switch to Ollama |
| `ChromaDB lock error` | Delete `.chroma_db/` folder and restart |
| Slow first load | Embedding model download on first run (~90MB) |

---

## 📄 License

MIT License — free to use, modify, and distribute.
