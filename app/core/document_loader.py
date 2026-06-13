"""Document loading utilities for supported file types."""

from __future__ import annotations

from pathlib import Path


def load_document(file_path: Path) -> str:
    """Load a document from disk and return its extracted text."""
    # Implement PDF, DOCX, TXT, and other parser integrations here.
    raise NotImplementedError("Document loading is not implemented yet.")

