"""
Structured logging system for RAG queries and results.
Stores logs in JSON format with full metadata.
"""
import json
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any
import threading

from config import LOGS_DIR, MAX_LOG_ENTRIES


class QueryLogger:
    """Thread-safe structured logger for RAG query results."""

    _lock = threading.Lock()

    def __init__(self, log_dir: Path = LOGS_DIR):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.json_log_file = self.log_dir / "query_logs.jsonl"
        self.csv_log_file = self.log_dir / "query_logs.csv"

        # Ensure CSV header exists
        if not self.csv_log_file.exists():
            self._write_csv_header()

    def _write_csv_header(self):
        headers = [
            "timestamp", "query", "response", "strategy", "llm_provider",
            "embedding_model", "retrieval_time_ms", "generation_time_ms",
            "total_time_ms", "num_retrieved_docs", "top_k", "session_id"
        ]
        with open(self.csv_log_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def log_query(
        self,
        query: str,
        response: str,
        strategy: str,
        llm_provider: str,
        embedding_model: str,
        retrieval_time_ms: float,
        generation_time_ms: float,
        total_time_ms: float,
        num_retrieved_docs: int,
        top_k: int,
        session_id: str = "",
        sources: list[dict] | None = None,
        extra: dict[str, Any] | None = None,
    ):
        """Log a single query result with full metadata."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response": response[:2000],  # Truncate very long responses
            "strategy": strategy,
            "llm_provider": llm_provider,
            "embedding_model": embedding_model,
            "retrieval_time_ms": round(retrieval_time_ms, 2),
            "generation_time_ms": round(generation_time_ms, 2),
            "total_time_ms": round(total_time_ms, 2),
            "num_retrieved_docs": num_retrieved_docs,
            "top_k": top_k,
            "session_id": session_id,
            "sources": sources or [],
            "extra": extra or {},
        }

        with self._lock:
            # JSON Lines log
            with open(self.json_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            # CSV log (flat fields only)
            with open(self.csv_log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    entry["timestamp"], entry["query"], entry["response"][:500],
                    entry["strategy"], entry["llm_provider"], entry["embedding_model"],
                    entry["retrieval_time_ms"], entry["generation_time_ms"],
                    entry["total_time_ms"], entry["num_retrieved_docs"],
                    entry["top_k"], entry["session_id"],
                ])

        return entry

    def get_logs(self, limit: int = 100) -> list[dict]:
        """Retrieve recent log entries."""
        if not self.json_log_file.exists():
            return []
        logs = []
        with open(self.json_log_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        logs.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return logs[-limit:]

    def get_logs_as_json(self) -> str:
        """Get all logs as a JSON string for download."""
        logs = self.get_logs(limit=MAX_LOG_ENTRIES)
        return json.dumps(logs, indent=2, ensure_ascii=False)

    def get_logs_as_csv_bytes(self) -> bytes:
        """Get CSV log file content as bytes for download."""
        if self.csv_log_file.exists():
            return self.csv_log_file.read_bytes()
        return b""

    def clear_logs(self):
        """Clear all log files."""
        with self._lock:
            if self.json_log_file.exists():
                self.json_log_file.unlink()
            if self.csv_log_file.exists():
                self.csv_log_file.unlink()
                self._write_csv_header()
