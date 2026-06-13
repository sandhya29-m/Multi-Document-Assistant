"""Processed-file tracking for duplicate PDF ingestion prevention."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from app.config import BASE_DIR


logger = logging.getLogger(__name__)

PROCESSED_FILES_PATH = BASE_DIR / "data" / "processed_files.json"


class ProcessedFileRecord(TypedDict):
    """Metadata persisted for each processed file hash."""

    source_file: str
    sha256: str
    chunk_count: int
    processed_at: str


class ProcessedFileTrackerError(Exception):
    """Raised when processed-file tracking cannot be completed."""


class ProcessedFileTracker:
    """Persist and query SHA256 hashes for already-ingested documents."""

    def __init__(self, tracking_path: Path = PROCESSED_FILES_PATH) -> None:
        """Initialize the tracker with a JSON persistence path."""
        self.tracking_path = tracking_path

    def calculate_sha256(self, file_path: str) -> str:
        """Calculate a SHA256 digest for a file using streaming reads."""
        path = Path(file_path)

        try:
            digest = hashlib.sha256()
            with path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError as exc:
            logger.exception("Failed to calculate SHA256 for file: %s", path)
            raise ProcessedFileTrackerError(
                f"Failed to calculate SHA256 for file: {path}"
            ) from exc

        return digest.hexdigest()

    def is_processed(self, sha256: str) -> bool:
        """Return True when the hash already exists in processed_files.json."""
        records = self.load_records()
        return sha256 in records

    def mark_processed(self, file_path: str, sha256: str, chunk_count: int) -> None:
        """Persist a processed-file record after successful vector storage."""
        records = self.load_records()
        path = Path(file_path)

        records[sha256] = {
            "source_file": path.name,
            "sha256": sha256,
            "chunk_count": chunk_count,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }

        self.save_records(records)
        logger.info("Tracked processed file: %s", path.name)

    def load_records(self) -> dict[str, ProcessedFileRecord]:
        """Load processed-file records from disk."""
        if not self.tracking_path.exists():
            return {}

        try:
            raw_data = json.loads(self.tracking_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.exception("Failed to read processed-files tracker")
            raise ProcessedFileTrackerError(
                f"Failed to read processed-files tracker: {self.tracking_path}"
            ) from exc

        if not isinstance(raw_data, dict):
            raise ProcessedFileTrackerError(
                f"Processed-files tracker must contain a JSON object: {self.tracking_path}"
            )

        return raw_data  # type: ignore[return-value]

    def save_records(self, records: dict[str, ProcessedFileRecord]) -> None:
        """Write processed-file records to disk."""
        try:
            self.tracking_path.parent.mkdir(parents=True, exist_ok=True)
            self.tracking_path.write_text(
                json.dumps(records, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.exception("Failed to write processed-files tracker")
            raise ProcessedFileTrackerError(
                f"Failed to write processed-files tracker: {self.tracking_path}"
            ) from exc

    def clear(self) -> None:
        """Reset processed-file tracking state."""
        self.save_records({})
        logger.info("Cleared processed-file tracking")


def ensure_processed_files_json() -> None:
    """Create processed_files.json if it does not already exist."""
    if not PROCESSED_FILES_PATH.exists():
        ProcessedFileTracker().save_records({})
