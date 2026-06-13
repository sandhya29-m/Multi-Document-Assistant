# Multi-Document RAG Application

## Project Overview

This project is a production-oriented Retrieval-Augmented Generation (RAG) application built with Python and Streamlit. It lets users upload multiple PDFs, extracts and chunks document text, generates embeddings, stores them in a persistent ChromaDB vector database, and answers questions using Groq while grounding responses only in uploaded document context.

The codebase is structured to be resume-worthy and interview-ready: each responsibility is isolated into testable modules, operational logs are written to `logs/app.log`, duplicate document ingestion is prevented with SHA256 tracking, and the Streamlit UI communicates through a single `RAGPipeline` facade.

## Features

- Multi-PDF upload through Streamlit.
- Page-level PDF extraction with `pypdf`.
- Text normalization and sliding-window chunking.
- Sentence-transformers embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Persistent ChromaDB storage with cosine similarity.
- SHA256 duplicate detection before ingestion.
- Durable `data/processed_files.json` tracking.
- Groq LLM answer generation using `llama-3.1-8b-instant`.
- Strict grounded prompt that prevents unsupported answers.
- Chat history stored in `st.session_state.chat_history`.
- Source citations with file, page, and chunk IDs.
- Response timing logs for ingestion, retrieval, embedding, storage, and answer generation.
- Unit tests for core production behaviors.

## Architecture Diagram

```mermaid
flowchart TD
    A["Streamlit UI app.py"] --> B["RAGPipeline"]
    B --> C["PDFLoader"]
    B --> D["TextCleaner + TextChunker"]
    B --> E["Embedder"]
    B --> F["Vector Store"]
    B --> G["Retriever"]
    B --> H["PromptBuilder"]
    B --> I["GroqLLMClient"]
    B --> J["ProcessedFileTracker"]
    C --> D
    D --> E
    E --> F
    G --> F
    G --> E
    H --> I
    J --> K["data/processed_files.json"]
    F --> L["Persistent ChromaDB"]
    I --> M["Groq API"]
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Environment Setup

Create a `.env` file from the example:

```bash
copy .env.example .env
```

On macOS or Linux:

```bash
cp .env.example .env
```

Then set your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Important defaults:

```env
CHROMA_DB_PATH=chroma_db
COLLECTION_NAME=document_collection
TOP_K=3
SIMILARITY_THRESHOLD=0.30
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
GROQ_MODEL=llama-3.1-8b-instant
```

## Running Instructions

Start the Streamlit app:

```bash
streamlit run app.py
```

Typical workflow:

1. Upload one or more PDF files in the sidebar.
2. Click `Process Documents`.
3. Ask questions in the chat input.
4. Review source citations under each assistant answer.
5. Use `Clear Database` to reset ChromaDB, chat history, and processed-file tracking.

## Screenshots

Add screenshots after running the app locally:

- `docs/screenshots/upload-and-process.png`
- `docs/screenshots/chat-with-citations.png`
- `docs/screenshots/clear-database.png`

Suggested screenshots:

- Sidebar showing uploaded PDFs.
- Chat response with source citations expanded.
- Logs or terminal output showing successful processing.

## Future Improvements

- Add OCR support for scanned PDFs.
- Add DOCX, TXT, CSV, and Markdown ingestion.
- Add reranking before answer generation.
- Add user authentication and per-user collections.
- Add async ingestion for large files.
- Add evaluation datasets for retrieval quality.
- Add Docker and deployment configuration.
- Add downloadable answer transcripts.
- Add source preview links for cited pages.

## Folder Structure

```text
.
├── app.py
├── app/
│   ├── config.py
│   ├── core/
│   │   ├── embedder.py
│   │   ├── llm_client.py
│   │   ├── pdf_loader.py
│   │   ├── processed_files.py
│   │   ├── prompt_builder.py
│   │   ├── rag_pipeline.py
│   │   ├── retriever.py
│   │   ├── text_chunker.py
│   │   ├── text_cleaner.py
│   │   └── vector_store.py
│   ├── components/
│   └── utils/
├── chroma_db/
├── data/
│   ├── processed_files.json
│   └── uploads/
├── logs/
│   └── app.log
├── tests/
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Interview Questions

1. What problem does RAG solve compared with sending a full PDF directly to an LLM?
2. Why does this project use a vector database?
3. How does SHA256 duplicate detection improve production ingestion?
4. Why should the UI communicate only with `RAGPipeline`?
5. How does chunk size and overlap affect retrieval quality?
6. Why is cosine similarity appropriate for embedding search?
7. What are the risks of scanned PDFs, and how would OCR improve coverage?
8. How does the prompt reduce hallucinations?
9. Why should embeddings be generated outside ChromaDB instead of using `embedding_function`?
10. How would you make this app multi-user?
11. How would you evaluate retrieval quality?
12. How would you monitor latency and failures in production?

## Testing

Run the test suite:

```bash
python -m pytest tests -q
```

Run a syntax check:

```bash
python -m compileall app app.py tests
```
