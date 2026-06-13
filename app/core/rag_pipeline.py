"""High-level orchestration for retrieval-augmented generation."""

from __future__ import annotations

import logging
from time import perf_counter
from pathlib import Path
from typing import Any

from app.core.embedder import Embedder, EmbeddingError
from app.core.llm_client import GroqLLMClient, LLMClientError
from app.core.pdf_loader import PDFLoader, PDFLoaderError, PDFPage
from app.core.processed_files import ProcessedFileTracker, ProcessedFileTrackerError
from app.core.prompt_builder import NO_ANSWER_MESSAGE, PromptBuilder
from app.core.retriever import RetrievalResult, Retriever, RetrieverError
from app.core.text_chunker import TextChunk, TextChunker
from app.core.vector_store import (
    VectorStoreError,
    add_documents,
    clear_database as clear_vector_database,
)


logger = logging.getLogger(__name__)


class RAGPipelineError(Exception):
    """Raised when a RAG pipeline operation fails."""


class RAGPipeline:
    """Facade used by the UI for ingestion, retrieval, and answer generation."""

    def __init__(
        self,
        pdf_loader: PDFLoader | None = None,
        text_chunker: TextChunker | None = None,
        embedder: Embedder | None = None,
        retriever: Retriever | None = None,
        prompt_builder: PromptBuilder | None = None,
        llm_client: GroqLLMClient | None = None,
        processed_file_tracker: ProcessedFileTracker | None = None,
    ) -> None:
        """Initialize pipeline components with production defaults."""
        self.pdf_loader = pdf_loader or PDFLoader()
        self.text_chunker = text_chunker or TextChunker()
        self.embedder = embedder or Embedder()
        self.retriever = retriever or Retriever(embedder=self.embedder)
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.llm_client = llm_client or GroqLLMClient()
        self.processed_file_tracker = processed_file_tracker or ProcessedFileTracker()

    def ingest_documents(self, file_paths: list[str]) -> int:
        """Process, embed, and store multiple PDF documents.

        Returns:
            The total number of stored chunks.
        """
        start_time = perf_counter()
        logger.info("Starting ingestion for %s document(s)", len(file_paths))
        total_chunks = 0
        skipped_duplicates = 0

        for file_path in file_paths:
            sha256 = self._calculate_file_hash(file_path)
            if self.processed_file_tracker.is_processed(sha256):
                skipped_duplicates += 1
                logger.info("Skipping duplicate file during ingestion: %s", file_path)
                continue

            chunks = self.process_pdf(file_path)
            embeddings = self.generate_embeddings(chunks)
            self.store_embeddings(chunks, embeddings)
            self._mark_file_processed(file_path, sha256, len(chunks))
            total_chunks += len(chunks)

        elapsed_seconds = perf_counter() - start_time
        logger.info(
            "Completed ingestion in %.3fs; stored %s chunks; skipped %s duplicate(s)",
            elapsed_seconds,
            total_chunks,
            skipped_duplicates,
        )
        return total_chunks

    def process_pdf(self, file_path: str) -> list[TextChunk]:
        """Load a PDF and split its pages into metadata-rich chunks."""
        start_time = perf_counter()
        logger.info("Processing PDF for ingestion: %s", file_path)

        try:
            pages: list[PDFPage] = self.pdf_loader.load_pdf(file_path)
        except PDFLoaderError as exc:
            logger.exception("Failed to load PDF: %s", file_path)
            raise RAGPipelineError(f"Failed to load PDF: {file_path}") from exc

        source_file = Path(file_path).name
        chunks = self.text_chunker.chunk_pages(pages, source_file=source_file)

        elapsed_seconds = perf_counter() - start_time
        logger.info(
            "Processed %s chunks from PDF in %.3fs: %s",
            len(chunks),
            elapsed_seconds,
            file_path,
        )
        return chunks

    def generate_embeddings(self, chunks: list[TextChunk]) -> list[list[float]]:
        """Generate embeddings for chunk text."""
        start_time = perf_counter()
        logger.info("Generating embeddings for %s chunk(s)", len(chunks))

        try:
            embeddings = self.embedder.embed_texts([chunk["text"] for chunk in chunks])
        except EmbeddingError as exc:
            logger.exception("Failed to generate chunk embeddings")
            raise RAGPipelineError("Failed to generate chunk embeddings") from exc

        elapsed_seconds = perf_counter() - start_time
        logger.info("Generated embeddings in %.3fs", elapsed_seconds)
        return embeddings

    def store_embeddings(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Store chunk text, metadata, IDs, and embeddings in ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        ids = [self._build_chunk_id(chunk) for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadata = [dict(chunk["metadata"]) for chunk in chunks]

        start_time = perf_counter()
        logger.info("Storing %s embedded chunk(s)", len(chunks))

        try:
            add_documents(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadata=metadata,
            )
        except VectorStoreError as exc:
            logger.exception("Failed to store embeddings")
            raise RAGPipelineError("Failed to store embeddings") from exc

        elapsed_seconds = perf_counter() - start_time
        logger.info("Stored embeddings in %.3fs", elapsed_seconds)

    def retrieve_context(self, question: str) -> list[RetrievalResult]:
        """Retrieve context chunks for a question."""
        start_time = perf_counter()
        logger.info("Retrieving context through RAG pipeline")

        try:
            context = self.retriever.retrieve(question)
        except RetrieverError as exc:
            logger.exception("Failed to retrieve context")
            raise RAGPipelineError("Failed to retrieve context") from exc

        elapsed_seconds = perf_counter() - start_time
        logger.info("Retrieved %s context chunk(s) in %.3fs", len(context), elapsed_seconds)
        return context

    def generate_answer(
        self,
        question: str,
        context: list[RetrievalResult],
    ) -> str:
        """Generate a grounded answer from a question and retrieved context."""
        start_time = perf_counter()
        if not context:
            elapsed_seconds = perf_counter() - start_time
            logger.info(
                "No retrieved context met threshold; returned fallback in %.3fs",
                elapsed_seconds,
            )
            return NO_ANSWER_MESSAGE

        messages = self.prompt_builder.build_messages(question=question, context=context)

        try:
            answer = self.llm_client.generate(messages)
        except LLMClientError as exc:
            logger.exception("Failed to generate answer")
            raise RAGPipelineError(f"Failed to generate answer: {exc}") from exc

        elapsed_seconds = perf_counter() - start_time
        logger.info("Generated answer in %.3fs", elapsed_seconds)
        return answer

    def ask(self, question: str) -> str:
        """Answer a user question using retrieval-augmented generation."""
        start_time = perf_counter()
        logger.info("RAGPipeline received question")
        context = self.retrieve_context(question)
        answer = self.generate_answer(question=question, context=context)
        elapsed_seconds = perf_counter() - start_time
        logger.info("Completed question answering in %.3fs", elapsed_seconds)
        return answer

    def clear_database(self) -> None:
        """Clear stored document embeddings from the vector database."""
        logger.warning("Clearing vector database through RAG pipeline")

        try:
            clear_vector_database()
            self.processed_file_tracker.clear()
        except VectorStoreError as exc:
            logger.exception("Failed to clear vector database")
            raise RAGPipelineError("Failed to clear vector database") from exc
        except ProcessedFileTrackerError as exc:
            logger.exception("Failed to clear processed-file tracker")
            raise RAGPipelineError("Failed to clear processed-file tracker") from exc

    def set_groq_api_key(self, api_key: str) -> None:
        """Configure the Groq API key for the current pipeline instance."""
        cleaned_api_key = api_key.strip()
        if not cleaned_api_key:
            raise ValueError("api_key cannot be empty")

        self.llm_client.api_key = cleaned_api_key
        self.llm_client._client = None
        logger.info("Configured Groq API key for current pipeline session")

    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate the file hash used for duplicate detection."""
        try:
            return self.processed_file_tracker.calculate_sha256(file_path)
        except ProcessedFileTrackerError as exc:
            logger.exception("Failed duplicate detection for file: %s", file_path)
            raise RAGPipelineError(f"Failed duplicate detection for file: {file_path}") from exc

    def _mark_file_processed(self, file_path: str, sha256: str, chunk_count: int) -> None:
        """Mark a file as processed after successful storage."""
        try:
            self.processed_file_tracker.mark_processed(file_path, sha256, chunk_count)
        except ProcessedFileTrackerError as exc:
            logger.exception("Failed to update processed-files tracker")
            raise RAGPipelineError("Failed to update processed-files tracker") from exc

    @staticmethod
    def _build_chunk_id(chunk: TextChunk) -> str:
        """Build a stable Chroma ID from chunk metadata."""
        metadata: dict[str, Any] = chunk["metadata"]
        source_file = str(metadata["source_file"]).replace("\\", "_").replace("/", "_")
        page_number = int(metadata["page_number"])
        chunk_id = int(metadata["chunk_id"])
        return f"{source_file}:page-{page_number}:chunk-{chunk_id}"


def answer_question(question: str) -> str:
    """Retrieve relevant context and generate a grounded answer."""
    return RAGPipeline().ask(question)
