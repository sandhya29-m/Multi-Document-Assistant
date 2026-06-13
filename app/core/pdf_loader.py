"""PDF loading utilities for extracting page-level text with pypdf."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader
from pypdf.errors import PdfReadError


logger = logging.getLogger(__name__)


class PDFLoaderError(Exception):
    """Base exception for PDF loading failures."""


class PDFFileNotFoundError(PDFLoaderError):
    """Raised when the requested PDF file does not exist."""


class PDFCorruptedError(PDFLoaderError):
    """Raised when pypdf cannot read a corrupted or invalid PDF."""


class PDFEmptyError(PDFLoaderError):
    """Raised when a PDF contains no pages."""


class PDFNoExtractableTextError(PDFLoaderError):
    """Raised when a PDF has pages but no extractable text."""


class PDFPage(TypedDict):
    """Text extracted from one PDF page."""

    page_number: int
    text: str


class PDFLoader:
    """Load PDF documents and extract text page by page."""

    def load_pdf(self, file_path: str) -> list[PDFPage]:
        """Extract text from a PDF while preserving page numbers.

        Args:
            file_path: Path to the PDF file on disk.

        Returns:
            A list of dictionaries with `page_number` and `text` keys.

        Raises:
            PDFFileNotFoundError: If the PDF path does not exist.
            PDFCorruptedError: If the PDF cannot be parsed.
            PDFEmptyError: If the PDF has no pages.
            PDFNoExtractableTextError: If all pages are empty or scanned.
        """
        path = Path(file_path)
        logger.info("PDF loading started: %s", path)

        if not path.is_file():
            logger.error("PDF file not found: %s", path)
            raise PDFFileNotFoundError(f"PDF file not found: {path}")

        try:
            reader = PdfReader(str(path))
            total_pages = len(reader.pages)
        except PdfReadError as exc:
            logger.exception("Corrupted or unreadable PDF encountered: %s", path)
            raise PDFCorruptedError(f"Unable to read PDF file: {path}") from exc
        except Exception as exc:
            logger.exception("Unexpected error while opening PDF: %s", path)
            raise PDFCorruptedError(f"Unable to open PDF file: {path}") from exc

        if total_pages == 0:
            logger.error("Empty PDF encountered: %s", path)
            raise PDFEmptyError(f"PDF contains no pages: {path}")

        pages: list[PDFPage] = []
        skipped_pages: list[int] = []

        for page_index, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception as exc:
                logger.exception(
                    "Error extracting text from page %s in %s",
                    page_index,
                    path,
                )
                raise PDFCorruptedError(
                    f"Unable to extract text from page {page_index}: {path}"
                ) from exc

            # Scanned pages and blank pages commonly return empty text.
            if not text:
                skipped_pages.append(page_index)
                continue

            pages.append({"page_number": page_index, "text": text})

        logger.info("Number of pages processed: %s", total_pages)
        logger.info("Pages skipped: %s", len(skipped_pages))

        if skipped_pages:
            logger.debug("Skipped page numbers for %s: %s", path, skipped_pages)

        if not pages:
            logger.error("PDF has no extractable text: %s", path)
            raise PDFNoExtractableTextError(
                f"PDF has no extractable text; it may be scanned or blank: {path}"
            )

        return pages

