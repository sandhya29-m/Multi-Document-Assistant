"""Streamlit UI for the Multi-Document RAG application."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import Any, TypedDict

import streamlit as st

from app.config import BASE_DIR, GROQ_API_KEY, configure_logging
from app.core.rag_pipeline import RAGPipeline, RAGPipelineError
from app.core.retriever import RetrievalResult


configure_logging()
logger = logging.getLogger(__name__)

UPLOAD_DIR = BASE_DIR / "data" / "uploads"


class ChatMessage(TypedDict, total=False):
    """Conversation message stored in Streamlit session state."""

    role: str
    content: str
    sources: list[RetrievalResult]


def get_pipeline() -> RAGPipeline:
    """Return one RAGPipeline instance for the current Streamlit session."""
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline()

    return st.session_state.rag_pipeline


def initialize_session_state() -> None:
    """Initialize Streamlit session keys used by the UI."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "uploaded_file_paths" not in st.session_state:
        st.session_state.uploaded_file_paths = []


def save_uploaded_files(uploaded_files: list[Any]) -> list[str]:
    """Persist uploaded PDFs and return their saved paths."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    for uploaded_file in uploaded_files:
        destination = UPLOAD_DIR / uploaded_file.name

        # Streamlit UploadedFile exposes bytes through getbuffer().
        destination.write_bytes(uploaded_file.getbuffer())
        saved_paths.append(str(destination))
        logger.info("Saved uploaded PDF: %s", destination)

    return saved_paths


def render_sidebar() -> None:
    """Render document upload and database management controls."""
    st.sidebar.header("Documents")

    if not GROQ_API_KEY:
        st.sidebar.warning(
            "Groq API key is missing. Enter it below or add GROQ_API_KEY to .env."
        )
        groq_api_key = st.sidebar.text_input(
            "Groq API Key",
            type="password",
            help="Used only for this Streamlit session.",
        )
        if groq_api_key:
            try:
                get_pipeline().set_groq_api_key(groq_api_key)
                st.sidebar.success("Groq API key configured for this session.")
            except ValueError:
                st.sidebar.warning("Enter a valid Groq API key.")
    else:
        st.sidebar.success(
            "Groq API key loaded from environment.",
        )

    uploaded_files = st.sidebar.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.sidebar.subheader("Uploaded Files")
        for uploaded_file in uploaded_files:
            st.sidebar.write(uploaded_file.name)

    process_clicked = st.sidebar.button("Process Documents", use_container_width=True)
    clear_clicked = st.sidebar.button("Clear Database", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.sidebar.warning("Please upload at least one PDF before processing.")
            return

        start_time = perf_counter()
        try:
            with st.spinner("Processing documents..."):
                saved_paths = save_uploaded_files(uploaded_files)
                chunk_count = get_pipeline().ingest_documents(saved_paths)
                st.session_state.uploaded_file_paths = saved_paths
            elapsed_seconds = perf_counter() - start_time
            logger.info("UI document processing completed in %.3fs", elapsed_seconds)
            if chunk_count == 0:
                st.sidebar.info("No new chunks were added. Duplicate files were skipped.")
            else:
                st.sidebar.success(f"Processed {chunk_count} document chunks.")
        except RAGPipelineError as exc:
            logger.exception("Document processing failed")
            st.sidebar.error(f"Could not process the documents: {exc}")
        except Exception as exc:
            logger.exception("Unexpected document processing error")
            st.sidebar.error(f"Unexpected processing error: {exc}")

    if clear_clicked:
        start_time = perf_counter()
        try:
            with st.spinner("Clearing database..."):
                get_pipeline().clear_database()
                st.session_state.chat_history = []
                st.session_state.uploaded_file_paths = []
            elapsed_seconds = perf_counter() - start_time
            logger.info("UI database clear completed in %.3fs", elapsed_seconds)
            st.sidebar.success("Database cleared.")
        except RAGPipelineError as exc:
            logger.exception("Database clear failed")
            st.sidebar.error(f"Could not clear the database: {exc}")
        except Exception as exc:
            logger.exception("Unexpected database clear error")
            st.sidebar.error(f"Unexpected clear error: {exc}")


def render_citations(sources: list[RetrievalResult]) -> None:
    """Render source citations for an assistant response."""
    if not sources:
        return

    with st.expander("Sources"):
        for source in sources:
            st.markdown(
                "Source File: {source_file}\n\n"
                "Page: {page_number}\n\n"
                "Chunk: {chunk_id}".format(
                    source_file=source["source_file"],
                    page_number=source["page_number"],
                    chunk_id=source["chunk_id"],
                )
            )
            st.divider()


def render_chat_history() -> None:
    """Display the conversation history from session state."""
    for message in st.session_state.chat_history:
        role = message["role"]
        with st.chat_message(role):
            st.markdown(message["content"])

            if role == "assistant":
                render_citations(message.get("sources", []))


def handle_user_question(question: str) -> None:
    """Run retrieval and answer generation for a user question."""
    start_time = perf_counter()
    user_message: ChatMessage = {"role": "user", "content": question}
    st.session_state.chat_history.append(user_message)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                pipeline = get_pipeline()
                sources = pipeline.retrieve_context(question)
                answer = pipeline.generate_answer(question=question, context=sources)

            st.markdown(answer)
            render_citations(sources)

            assistant_message: ChatMessage = {
                "role": "assistant",
                "content": answer,
                "sources": sources,
            }
            st.session_state.chat_history.append(assistant_message)
            elapsed_seconds = perf_counter() - start_time
            logger.info("UI question answered in %.3fs", elapsed_seconds)
        except RAGPipelineError as exc:
            logger.exception("Question answering failed")
            message = f"Sorry, I could not answer that question: {exc}"
            st.error(message)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": message, "sources": []}
            )
        except Exception as exc:
            logger.exception("Unexpected question answering error")
            message = f"Unexpected error while answering: {exc}"
            st.error(message)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": message, "sources": []}
            )


def main() -> None:
    """Render the Streamlit app."""
    st.set_page_config(
        page_title="Multi-Document RAG",
        page_icon=":books:",
        layout="wide",
    )

    initialize_session_state()
    render_sidebar()

    st.title("Multi-Document RAG")

    render_chat_history()

    question = st.chat_input("Ask a question about your uploaded documents")
    if question:
        handle_user_question(question)


if __name__ == "__main__":
    main()
