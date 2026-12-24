"""Centralized configuration for Agentic_BI.

Loads environment variables from `.env` and pins all caches, databases,
uploads, and report outputs inside the project directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _resolve_path(env_key: str, default_rel: str) -> Path:
    raw = os.getenv(env_key, default_rel).strip()
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    project_root: Path = PROJECT_ROOT

    # LLM settings
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama").strip().lower())
    ollama_base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip())
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip())
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip())

    # Embeddings
    embedding_model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip())
    embedding_device: str = Field(default_factory=lambda: os.getenv("EMBEDDING_DEVICE", "cpu").strip())

    # Local storage paths
    hf_home: Path = Field(default_factory=lambda: _resolve_path("HF_HOME", "./storage/hf_cache"))
    duckdb_path: Path = Field(default_factory=lambda: _resolve_path("DUCKDB_PATH", "./storage/duckdb/agentic_bi.duckdb"))
    qdrant_path: Path = Field(default_factory=lambda: _resolve_path("QDRANT_PATH", "./storage/qdrant_db"))
    qdrant_collection: str = Field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "business_docs").strip())
    uploads_dir: Path = Field(default_factory=lambda: _resolve_path("UPLOADS_DIR", "./data/uploads"))
    sample_data_dir: Path = Field(default_factory=lambda: _resolve_path("SAMPLE_DATA_DIR", "./data/sample"))
    reports_dir: Path = Field(default_factory=lambda: _resolve_path("REPORTS_DIR", "./outputs/reports"))

    def ensure_directories(self) -> None:
        """Create required local directories and pin HF_HOME in process env."""
        for directory in (
            self.hf_home,
            self.duckdb_path.parent,
            self.qdrant_path,
            self.uploads_dir,
            self.sample_data_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(self.hf_home)


settings = Settings()
settings.ensure_directories()
