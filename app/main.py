"""Streamlit entry point for the Multi-Document RAG application."""

from __future__ import annotations

import logging

import streamlit as st

from app.config import configure_logging


configure_logging()
logger = logging.getLogger(__name__)


def main() -> None:
    """Render the initial Streamlit application shell."""
    logger.info("Starting Multi-Document RAG application")

    st.set_page_config(
        page_title="Multi-Document RAG",
        page_icon=":books:",
        layout="wide",
    )

    st.title("Multi-Document RAG")
    st.write("Upload documents, index them, and ask grounded questions.")


if __name__ == "__main__":
    main()
