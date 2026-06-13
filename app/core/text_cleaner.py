"""Text cleaning utilities for preparing extracted document text."""

from __future__ import annotations

import logging
import re
import unicodedata


logger = logging.getLogger(__name__)


class TextCleaner:
    """Normalize and clean text while preserving sentence structure."""

    _blank_lines_pattern = re.compile(r"\n\s*\n+")
    _horizontal_whitespace_pattern = re.compile(r"[^\S\n]+")

    def clean_text(self, text: str) -> str:
        """Clean a single text block.

        Args:
            text: Raw text extracted from a document page or source.

        Returns:
            Cleaned text. Empty or whitespace-only input returns an empty string.
        """
        if not text or not text.strip():
            logger.debug("Skipping empty text block during cleaning")
            return ""

        logger.debug("Cleaning text block with %s characters", len(text))

        # Normalize Unicode variants without changing punctuation semantics.
        normalized_text = unicodedata.normalize("NFKC", text)

        # Normalize line endings first so later whitespace rules are predictable.
        normalized_text = normalized_text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove excessive spaces and tabs while keeping newline boundaries.
        normalized_text = self._horizontal_whitespace_pattern.sub(" ", normalized_text)

        # Trim each line and drop empty lines created by extraction noise.
        lines = [line.strip() for line in normalized_text.split("\n")]
        non_empty_lines = [line for line in lines if line]

        # Rejoin lines with newlines to preserve page-level sentence boundaries.
        cleaned_text = "\n".join(non_empty_lines)

        # Collapse repeated blank lines defensively if upstream text retained any.
        cleaned_text = self._blank_lines_pattern.sub("\n", cleaned_text).strip()

        logger.debug("Cleaned text block now has %s characters", len(cleaned_text))
        return cleaned_text

    def clean_blocks(self, text_blocks: list[str]) -> list[str]:
        """Clean multiple text blocks and remove blocks that become empty."""
        cleaned_blocks = [self.clean_text(block) for block in text_blocks]
        non_empty_blocks = [block for block in cleaned_blocks if block]

        removed_count = len(text_blocks) - len(non_empty_blocks)
        logger.info("Removed empty text blocks: %s", removed_count)

        return non_empty_blocks

