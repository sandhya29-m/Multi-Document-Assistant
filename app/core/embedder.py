"""Sentence-transformers embedding generation for document chunks and queries."""

from __future__ import annotations

import logging
from typing import Any


logger = logging.getLogger(__name__)


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32


class EmbeddingError(Exception):
    """Raised when embedding model loading or generation fails."""


class Embedder:
    """Lazy-loading wrapper around a sentence-transformers model."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        """Create an embedder without loading the model immediately."""
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        """Load and return the sentence-transformers model lazily."""
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                logger.exception("Failed to load embedding model: %s", self.model_name)
                raise EmbeddingError(
                    f"Failed to load embedding model: {self.model_name}"
                ) from exc

        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts in batches.

        Args:
            texts: Input strings to embed. Empty or whitespace-only strings are
                ignored because they cannot produce useful retrieval vectors.

        Returns:
            Embeddings as plain Python lists of floats.

        Raises:
            EmbeddingError: If embedding generation fails.
        """
        valid_texts = [text for text in texts if text and text.strip()]

        if not valid_texts:
            logger.info("No valid texts provided for embedding")
            return []

        logger.info(
            "Generating embeddings for %s texts with batch size %s",
            len(valid_texts),
            self.batch_size,
        )

        embeddings: list[list[float]] = []

        try:
            for start in range(0, len(valid_texts), self.batch_size):
                batch = valid_texts[start : start + self.batch_size]
                logger.debug(
                    "Embedding batch %s-%s of %s",
                    start + 1,
                    start + len(batch),
                    len(valid_texts),
                )

                # convert_to_numpy=False keeps the result easy to serialize.
                batch_embeddings = self.model.encode(
                    batch,
                    batch_size=self.batch_size,
                    convert_to_numpy=False,
                    show_progress_bar=False,
                )
                embeddings.extend(self._to_float_lists(batch_embeddings))
        except Exception as exc:
            if isinstance(exc, EmbeddingError):
                raise
            logger.exception("Failed to generate embeddings")
            raise EmbeddingError("Failed to generate embeddings") from exc

        logger.info("Generated %s embeddings", len(embeddings))
        return embeddings

    @staticmethod
    def _to_float_lists(embeddings: Any) -> list[list[float]]:
        """Convert model output into plain lists of floats."""
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()

        return [[float(value) for value in embedding] for embedding in embeddings]

