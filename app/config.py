"""Central configuration for the Multi-Document RAG application.

Environment variables are loaded from a local `.env` file using
`python-dotenv`. Defaults are intentionally development-friendly, while
production deployments should override sensitive values and environment-
specific paths through environment variables.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv


# Project paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
ENV_FILE: Path = BASE_DIR / ".env"
LOG_DIR: Path = BASE_DIR / "logs"
LOG_FILE: Path = LOG_DIR / "app.log"

# Load `.env` before reading any settings.
load_dotenv(dotenv_path=ENV_FILE)


def _get_int(name: str, default: int) -> int:
    """Read an integer environment variable with a safe fallback."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    """Read a float environment variable with a safe fallback."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _get_path(name: str, default: Path) -> Path:
    """Read a path environment variable and resolve it from the project root."""
    value = os.getenv(name)
    if not value:
        return default

    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


# Vector database settings
CHROMA_DB_PATH: Path = _get_path("CHROMA_DB_PATH", BASE_DIR / "chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "document_collection")

# Retrieval settings
TOP_K: int = _get_int("TOP_K", 3)
SIMILARITY_THRESHOLD: float = _get_float("SIMILARITY_THRESHOLD", 0.30)

# Document chunking settings
CHUNK_SIZE: int = _get_int("CHUNK_SIZE", 1000)
CHUNK_OVERLAP: int = _get_int("CHUNK_OVERLAP", 200)

# Model settings
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# Logging settings
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()


def configure_logging() -> None:
    """Configure file and console logging for the application."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
