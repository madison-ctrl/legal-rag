# Legal RAG - Multi-Modal Document Analysis System

A comprehensive Retrieval-Augmented Generation (RAG) system designed for legal document analysis across cannabis social equity justice cases. This system handles multi-modal content including PDFs, videos, images, audio, and charts with rigorous metadata tracking and citation preservation.

## Features

- **Multi-Modal Document Processing**: Handle PDFs, videos, images, audio files, and charts
- **Legal-Aware Chunking**: Citation-preserving, semantic chunking optimized for legal documents
- **Hybrid Search**: Combines vector similarity with BM25 keyword search
- **Dual LLM Support**: Routes queries between OpenAI GPT-4 and Anthropic Claude
- **Reranking**: Cohere-powered reranking for improved retrieval accuracy
- **Citation Tracking**: Every response includes source documents with page/timestamp references
- **Multiple Interfaces**: CLI, REST API, Web UI (Streamlit), and Jupyter notebooks

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DOCUMENT INGESTION                          │
├─────────────┬─────────────┬─────────────┬─────────────┬────────┤
│    PDFs     │   Videos    │   Images    │   Audio     │ Charts │
│  PyMuPDF    │  FFmpeg +   │  GPT-4o     │  Whisper    │ GPT-4o │
│ Unstructured│  Whisper    │  Vision     │             │ Vision │
└──────┬──────┴──────┬──────┴──────┬──────┴──────┬──────┴───┬────┘
       └─────────────┴──────┬──────┴─────────────┴──────────┘
                            ▼
              ┌─────────────────────────────┐
              │   CHUNKING + METADATA       │
              │   - Semantic chunking       │
              │   - Legal citation aware    │
              │   - Hierarchical structure  │
              └─────────────┬───────────────┘
                            ▼
              ┌─────────────────────────────┐
              │   QDRANT VECTOR DATABASE    │
              │   (Local Docker Container)  │
              └─────────────┬───────────────┘
                            ▼
              ┌─────────────────────────────┐
              │   RAG QUERY PIPELINE        │
              │   - Hybrid search           │
              │   - Reranking               │
              │   - LLM routing             │
              └─────────────┬───────────────┘
                            ▼
       ┌────────────┬───────┴───────┬────────────┐
       ▼            ▼               ▼            ▼
   ┌───────┐   ┌────────┐    ┌──────────┐  ┌──────────┐
   │  CLI  │   │  API   │    │   Web    │  │ Notebook │
   └───────┘   └────────┘    └──────────┘  └──────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker and Docker Compose
- FFmpeg (for video/audio processing)
- API keys for OpenAI, Anthropic, and Cohere

### Installation

1. **Clone and setup environment:**
```bash
cd legal-rag
cp .env.example .env
# Edit .env with your API keys
```

2. **Install dependencies:**
```bash
# Using Poetry (recommended)
poetry install

# Or using pip
pip install -e .
```

3. **Start Qdrant vector database:**
```bash
docker-compose up -d
```

4. **Verify installation:**
```bash
legal-rag --help
```

### Usage

#### Ingest Documents

```bash
# Ingest a single document
legal-rag ingest /path/to/document.pdf --case-id case_1

# Ingest all documents in a directory
legal-rag ingest-dir ./data/raw/case_1 --case-id case_1 --recursive

# Ingest with specific document type
legal-rag ingest /path/to/deposition.pdf --case-id case_1 --doc-type deposition
```

#### Query the System

```bash
# Simple query
legal-rag query "What are the main allegations in the complaint?"

# Query with case filter
legal-rag query "Timeline of events" --case-id case_1

# Query with document type filter
legal-rag query "Witness statements" --doc-type deposition
```

#### Start Web Interface

```bash
# Start Streamlit web app
legal-rag web

# Start API server
legal-rag api --port 8000
```

## Project Structure

```
legal-rag/
├── src/
│   ├── config.py               # Settings and constants
│   ├── ingestion/              # Document processing
│   │   ├── pdf_processor.py
│   │   ├── video_processor.py
│   │   ├── audio_processor.py
│   │   ├── image_processor.py
│   │   └── pipeline.py
│   ├── chunking/               # Smart chunking
│   │   ├── semantic_chunker.py
│   │   ├── legal_chunker.py
│   │   └── metadata_extractor.py
│   ├── embeddings/             # Embedding generation
│   │   └── embedder.py
│   ├── vectordb/               # Qdrant operations
│   │   ├── client.py
│   │   └── collections.py
│   ├── retrieval/              # RAG pipeline
│   │   ├── hybrid_search.py
│   │   ├── reranker.py
│   │   └── rag_chain.py
│   ├── llm/                    # LLM providers
│   │   ├── router.py
│   │   └── prompts.py
│   └── interfaces/             # User interfaces
│       ├── cli.py
│       ├── api.py
│       └── web.py
├── notebooks/                  # Jupyter notebooks
├── data/
│   ├── raw/                    # Original documents
│   └── processed/              # Extracted content
└── tests/
```

## Document Organization

Organize your legal documents by case:

```
data/raw/
├── case_1/                     # First case
│   ├── complaints/
│   ├── depositions/
│   ├── exhibits/
│   └── evidence/
├── case_2/                     # Second case
│   └── ...
└── case_3/                     # Third case
    └── ...
```

## Supported Document Types

| Type | Extensions | Processing |
|------|------------|------------|
| PDF | .pdf | Text extraction, OCR, embedded images |
| Video | .mp4, .mov, .avi | Transcription, keyframe extraction |
| Audio | .mp3, .wav, .m4a | Whisper transcription |
| Images | .jpg, .png, .gif | GPT-4 Vision analysis |
| Documents | .docx, .doc | Text extraction |

## Configuration

### Chunking Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| CHUNK_SIZE | 1024 | Target chunk size in tokens |
| CHUNK_OVERLAP | 128 | Overlap between chunks |

### Embedding Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| EMBEDDING_MODEL | text-embedding-3-large | OpenAI embedding model |
| EMBEDDING_DIMENSIONS | 3072 | Vector dimensions |

## License

Private - For legal case analysis only.

