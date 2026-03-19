"""
Global configuration for the RAG Playground application.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
CACHE_DIR = BASE_DIR / ".cache"
CHROMA_DIR = BASE_DIR / ".chroma_db"
BM25_DIR = BASE_DIR / ".bm25_index"

for d in [DATA_DIR, LOGS_DIR, CACHE_DIR, CHROMA_DIR, BM25_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Chunking ────────────────────────────────────────────────────────────────
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# ─── Retrieval ────────────────────────────────────────────────────────────────
DEFAULT_TOP_K = 5
HYBRID_DENSE_WEIGHT = 0.6
HYBRID_SPARSE_WEIGHT = 0.4

# ─── Embedding Models ────────────────────────────────────────────────────────
EMBEDDING_MODELS = {
    "all-MiniLM-L6-v2": {
        "type": "sentence_transformer",
        "model_name": "all-MiniLM-L6-v2",
        "dimension": 384,
    },
    "Qwen (Nebius)": {
        "type": "nebius",
        "model_name": "BAAI/bge-en-icl",
        "dimension": 4096,
    },
}

DEFAULT_EMBEDDING = "all-MiniLM-L6-v2"

# ─── LLM Providers ───────────────────────────────────────────────────────────
LLM_PROVIDERS = {
    "Ollama (Local)": {
        "type": "ollama",
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "default_model": "llama3.2",
    },
    "GPT OSS (Nebius)": {
        "type": "nebius",
        "api_key": os.getenv("NEBIUS_API_KEY", ""),
        "base_url": os.getenv("NEBIUS_BASE_URL", "https://api.studio.nebius.com/v1/"),
        "default_model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    },
    "Gemini 2.0": {
        "type": "gemini",
        "api_key": os.getenv("GEMINI_API_KEY", ""),
        "default_model": "gemini-2.0-flash",
    },
}

DEFAULT_LLM = "Ollama (Local)"

# ─── RAG Strategies ──────────────────────────────────────────────────────────
RAG_STRATEGIES = ["Standard RAG", "Hybrid RAG", "COG-RAG"]
DEFAULT_STRATEGY = "Standard RAG"

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_FORMAT = "json"  # "json" or "csv"
MAX_LOG_ENTRIES = 10000

# ─── Cache TTL (seconds) ─────────────────────────────────────────────────────
CACHE_TTL_EMBEDDINGS = 3600 * 24  # 24 hours
CACHE_TTL_RETRIEVAL = 3600        # 1 hour
CACHE_TTL_LLM = 3600 * 6         # 6 hours
