"""Groq LLM client for grounded answer generation."""

from __future__ import annotations

import logging
from typing import Any

from app.config import GROQ_API_KEY
from app.core.prompt_builder import ChatMessage


logger = logging.getLogger(__name__)

GROQ_MODEL = "llama-3.1-8b-instant"
TEMPERATURE = 0.1
MAX_TOKENS = 1024


class LLMClientError(Exception):
    """Raised when Groq client setup or generation fails."""


class GroqLLMClient:
    """Lazy Groq chat-completions client."""

    def __init__(
        self,
        api_key: str | None = GROQ_API_KEY,
        model: str = GROQ_MODEL,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        """Create an LLM client without initializing the provider immediately."""
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client: Any | None = None

    @property
    def client(self) -> Any:
        """Initialize and return the Groq client lazily."""
        if self._client is None:
            if not self.api_key:
                logger.error("GROQ_API_KEY is not configured")
                raise LLMClientError(
                    "Groq API key is missing. Add GROQ_API_KEY to .env and "
                    "restart the Streamlit app."
                )

            logger.info("Initializing Groq client")
            try:
                from groq import Groq

                self._client = Groq(api_key=self.api_key)
            except Exception as exc:
                logger.exception("Failed to initialize Groq client")
                raise LLMClientError("Failed to initialize Groq client") from exc

        return self._client

    def generate(self, messages: list[ChatMessage]) -> str:
        """Generate an answer from chat messages using Groq."""
        logger.info("Generating answer with Groq model: %s", self.model)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            answer = response.choices[0].message.content
        except LLMClientError:
            raise
        except Exception as exc:
            logger.exception("Groq answer generation failed")
            raise LLMClientError(f"Groq answer generation failed: {exc}") from exc

        if not answer:
            logger.error("Groq returned an empty answer")
            raise LLMClientError("Groq returned an empty answer")

        return str(answer).strip()
