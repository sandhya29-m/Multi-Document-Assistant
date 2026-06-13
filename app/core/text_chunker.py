"""Sliding-window text chunking with document metadata preservation."""

from __future__ import annotations

import logging
from typing import Any, TypedDict

from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.core.text_cleaner import TextCleaner


logger = logging.getLogger(__name__)


class ChunkMetadata(TypedDict):
    """Metadata attached to each text chunk."""

    source_file: str
    page_number: int
    chunk_id: int


class TextChunk(TypedDict):
    """Chunk text and its retrieval metadata."""

    text: str
    metadata: ChunkMetadata


class TextChunker:
    """Create overlapping character chunks from page-level document text."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        cleaner: TextCleaner | None = None,
    ) -> None:
        """Initialize the chunker with sliding-window settings."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.cleaner = cleaner or TextCleaner()

    def chunk_pages(self, pages: list[dict[str, Any]], source_file: str) -> list[TextChunk]:
        """Chunk page-level text while preserving source and page metadata.

        Args:
            pages: Page dictionaries containing at least `page_number` and `text`.
            source_file: Original file name to attach to every chunk.

        Returns:
            A list of chunk dictionaries with text and metadata.
        """
        logger.info("Text chunking started for source file: %s", source_file)

        chunks: list[TextChunk] = []
        chunk_id = 1

        for page in pages:
            page_number = int(page["page_number"])
            cleaned_text = self.cleaner.clean_text(str(page.get("text", "")))

            if not cleaned_text:
                logger.debug(
                    "Skipping empty page text during chunking: %s page %s",
                    source_file,
                    page_number,
                )
                continue

            for chunk_text in self._sliding_window(cleaned_text):
                chunks.append(
                    {
                        "text": chunk_text,
                        "metadata": {
                            "source_file": source_file,
                            "page_number": page_number,
                            "chunk_id": chunk_id,
                        },
                    }
                )
                chunk_id += 1

        logger.info("Generated %s chunks for source file: %s", len(chunks), source_file)
        return chunks

    def _sliding_window(self, text: str) -> list[str]:
        """Split text into overlapping character windows."""
        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end].strip()

            # Stripping may remove a boundary-only chunk; skip it if empty.
            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break

            start += step

        return chunks

