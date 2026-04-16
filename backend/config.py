"""
config.py — Centralised, validated settings loaded from .env

All other modules import from here. Never read os.environ directly elsewhere.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings  # pydantic v2 split package

# ---------------------------------------------------------------------------
# Load .env from the directory that contains this file (backend/)
# ---------------------------------------------------------------------------
_ENV_FILE = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=_ENV_FILE, override=False)


class Settings(BaseSettings):
    """
    All application settings, sourced from .env / environment variables.

    Pydantic performs type coercion and validation at instantiation time so
    mis-configured deployments fail loudly on startup.
    """

    # ── LLM & Embedding model ────────────────────────────────────────────────
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")

    # ── Vector store ─────────────────────────────────────────────────────────
    vector_backend: Literal["chroma", "pinecone"] = Field(
        default="chroma", alias="VECTOR_BACKEND"
    )
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    pinecone_index: str = Field(default="order-index", alias="PINECONE_INDEX")

    # ── Embedding model ───────────────────────────────────────────────────────
    embed_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBED_MODEL")

    # ── Storage paths (stored as strings, resolved to Path via property) ─────
    upload_dir: str = Field(default="./uploads", alias="UPLOAD_DIR")
    chroma_dir: str = Field(default="./chroma_db", alias="CHROMA_DIR")
    db_path: str = Field(default="./orders.db", alias="DB_PATH")

    # ── Ingestion tuning ─────────────────────────────────────────────────────
    max_upload_files: int = Field(default=1000, alias="MAX_UPLOAD_FILES")
    chunk_size: int = Field(default=512, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=64, alias="CHUNK_OVERLAP")

    # ── Retrieval tuning ─────────────────────────────────────────────────────
    top_k_retrieval: int = Field(default=8, alias="TOP_K_RETRIEVAL")

    # ── Memory ───────────────────────────────────────────────────────────────
    max_chat_history: int = Field(default=20, alias="MAX_CHAT_HISTORY")

    # ── CORS / Dev ───────────────────────────────────────────────────────────
    allowed_origins: list[str] = Field(
        default=["http://localhost:5173", "http://127.0.0.1:5173"],
        alias="ALLOWED_ORIGINS",
    )

    model_config = {
        "populate_by_name": True,   # allow both alias and field name
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",          # silently drop unknown vars
    }

    # ── Validators ───────────────────────────────────────────────────────────
    @field_validator("chunk_overlap")
    @classmethod
    def overlap_less_than_chunk(cls, v: int, info) -> int:  # type: ignore[override]
        # `info.data` is only populated for prior fields in pydantic v2
        chunk_size = info.data.get("chunk_size", 512)
        if v >= chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({v}) must be less than CHUNK_SIZE ({chunk_size})"
            )
        return v

    @model_validator(mode="after")
    def validate_vector_backend_credentials(self) -> "Settings":
        if self.vector_backend == "pinecone" and not self.pinecone_api_key:
            raise ValueError(
                "PINECONE_API_KEY must be set when VECTOR_BACKEND=pinecone"
            )
        return self

    @model_validator(mode="after")
    def validate_openai_credentials(self) -> "Settings":
        if not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY must be set for the LLM."
            )
        return self

    # ── Path helpers (resolve relative paths against CWD at runtime) ──────────
    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def chroma_path(self) -> Path:
        p = Path(self.chroma_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_file(self) -> Path:
        return Path(self.db_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached singleton Settings instance.

    Use this everywhere:
        from config import get_settings
        settings = get_settings()
    """
    settings = Settings()
    _configure_logging()
    return settings


def _configure_logging() -> None:
    """Configure root logger once when settings are first loaded."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Silence noisy third-party loggers
    for noisy in ("httpx", "httpcore", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    s = get_settings()
    print("=== Settings loaded successfully ===")
    print(f"  vector_backend   : {s.vector_backend}")
    print(f"  embed_model      : {s.embed_model}")
    print(f"  upload_path      : {s.upload_path}")
    print(f"  chroma_path      : {s.chroma_path}")
    print(f"  db_file          : {s.db_file}")
    print(f"  chunk_size       : {s.chunk_size}")
    print(f"  chunk_overlap    : {s.chunk_overlap}")
    print(f"  top_k_retrieval  : {s.top_k_retrieval}")
    print(f"  max_chat_history : {s.max_chat_history}")
