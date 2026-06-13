"""Prompt construction for grounded document question answering."""

from __future__ import annotations

import logging
from typing import TypedDict

from app.core.retriever import RetrievalResult


logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an AI Document Assistant.

You MUST answer ONLY using the provided context.

Never use outside knowledge.

Never invent facts.

If the answer is not present in the context, respond exactly:

"I could not find that information in the uploaded document."
"""

NO_ANSWER_MESSAGE = "I could not find that information in the uploaded document."


class ChatMessage(TypedDict):
    """Chat message payload sent to the LLM provider."""

    role: str
    content: str


class PromptBuilder:
    """Build grounded prompts from retrieved document context."""

    def build_messages(
        self,
        question: str,
        context: list[RetrievalResult],
    ) -> list[ChatMessage]:
        """Build Groq-compatible chat messages for a RAG answer."""
        logger.debug("Building prompt with %s retrieved context chunks", len(context))

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": self._build_user_prompt(question=question, context=context),
            },
        ]

    def _build_user_prompt(
        self,
        question: str,
        context: list[RetrievalResult],
    ) -> str:
        """Create the user message containing context and question."""
        context_text = self._format_context(context)

        return (
            "Context:\n"
            f"{context_text}\n\n"
            "Question:\n"
            f"{question.strip()}\n\n"
            "Answer using only the context above."
        )

    @staticmethod
    def _format_context(context: list[RetrievalResult]) -> str:
        """Format retrieved chunks with source metadata for attribution."""
        if not context:
            return "No relevant context was retrieved."

        formatted_chunks: list[str] = []
        for index, chunk in enumerate(context, start=1):
            formatted_chunks.append(
                "[Context {index} | source_file={source_file} | page={page_number} | "
                "chunk_id={chunk_id} | score={score:.4f}]\n{text}".format(
                    index=index,
                    source_file=chunk["source_file"],
                    page_number=chunk["page_number"],
                    chunk_id=chunk["chunk_id"],
                    score=chunk["score"],
                    text=chunk["text"],
                )
            )

        return "\n\n".join(formatted_chunks)

