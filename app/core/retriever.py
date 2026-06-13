"""Retriever logic for finding relevant chunks in the vector database."""

from __future__ import annotations

import logging
from typing import Any, TypedDict

from app.core.embedder import Embedder, EmbeddingError
from app.core.vector_store import VectorStoreError, query as query_vector_store


logger = logging.getLogger(__name__)

TOP_K = 3
SIMILARITY_THRESHOLD = 0.30


class RetrieverError(Exception):
    """Raised when retrieval cannot be completed."""


class RetrievalResult(TypedDict):
    """A relevant document chunk returned from retrieval."""

    text: str
    score: float
    source_file: str
    page_number: int
    chunk_id: int


class Retriever:
    """Retrieve relevant document chunks for user questions."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        top_k: int = TOP_K,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ) -> None:
        """Initialize a retriever with embedding and filtering settings."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not 0 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1")

        self.embedder = embedder or Embedder()
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(self, question: str) -> list[RetrievalResult]:
        """Retrieve chunks whose cosine similarity exceeds the threshold.

        Args:
            question: User question to embed and search against ChromaDB.

        Returns:
            A list of retrieval results sorted in the order returned by ChromaDB.
            If no chunk exceeds the threshold, an empty list is returned.

        Raises:
            RetrieverError: If embedding generation or vector search fails.
        """
        if not question or not question.strip():
            logger.info("Empty question received for retrieval")
            return []

        logger.info("Retrieving context for question with top_k=%s", self.top_k)

        try:
            question_embeddings = self.embedder.embed_texts([question])
        except EmbeddingError as exc:
            logger.exception("Failed to embed retrieval question")
            raise RetrieverError("Failed to embed retrieval question") from exc

        if not question_embeddings:
            logger.info("Question produced no embedding")
            return []

        try:
            raw_results = query_vector_store(
                query_embeddings=question_embeddings,
                n_results=self.top_k,
            )
        except VectorStoreError as exc:
            logger.exception("Failed to query vector store for retrieval")
            raise RetrieverError("Failed to query vector store for retrieval") from exc

        results = self._format_results(raw_results)
        filtered_results = [
            result
            for result in results
            if result["score"] >= self.similarity_threshold
        ]

        logger.info(
            "Retrieved %s chunks; %s met similarity threshold %.2f",
            len(results),
            len(filtered_results),
            self.similarity_threshold,
        )

        return filtered_results

    def _format_results(self, raw_results: dict[str, Any]) -> list[RetrievalResult]:
        """Convert raw ChromaDB output into application retrieval results."""
        documents = raw_results.get("documents") or [[]]
        metadatas = raw_results.get("metadatas") or [[]]
        distances = raw_results.get("distances") or [[]]

        first_documents = documents[0] if documents else []
        first_metadatas = metadatas[0] if metadatas else []
        first_distances = distances[0] if distances else []

        formatted_results: list[RetrievalResult] = []

        for document, metadata, distance in zip(
            first_documents,
            first_metadatas,
            first_distances,
        ):
            similarity_score = self._cosine_similarity_from_distance(float(distance))

            formatted_results.append(
                {
                    "text": str(document),
                    "score": similarity_score,
                    "source_file": str(metadata.get("source_file", "")),
                    "page_number": int(metadata.get("page_number", 0)),
                    "chunk_id": int(metadata.get("chunk_id", 0)),
                }
            )

        return formatted_results

    @staticmethod
    def _cosine_similarity_from_distance(distance: float) -> float:
        """Convert Chroma cosine distance into a bounded similarity score."""
        return max(0.0, min(1.0, 1.0 - distance))


def retrieve_context(query: str) -> list[RetrievalResult]:
    """Retrieve relevant context passages for a user query."""
    return Retriever().retrieve(query)
