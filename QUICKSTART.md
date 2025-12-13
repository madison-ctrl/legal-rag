# Quick Start Guide

## 1. Setup

```bash
# Navigate to project
cd /Users/madisonshockley/Cursor/legal-rag

# Activate virtual environment
source venv/bin/activate

# Install dependencies (run this after fixing pyproject.toml)
poetry install
# OR with pip:
pip install -r requirements.txt
```

## 2. Configure API Keys

Edit `.env` file with your API keys:
```bash
OPENAI_API_KEY=sk-your-key-here
ANTHROPIC_API_KEY=sk-ant-your-key-here
COHERE_API_KEY=your-cohere-key-here
```

## 3. Start Qdrant

```bash
docker-compose up -d
```

## 4. Initialize System

```bash
legal-rag init
```

## 5. Ingest Documents

```bash
# Single document
legal-rag ingest /path/to/document.pdf --case-id case_1

# Entire directory
legal-rag ingest-dir ./data/raw/case_1 --case-id case_1 --recursive

# Your existing documents
legal-rag ingest-dir /Users/madisonshockley/Cursor/legal-defense-site/public/documents --case-id case_1
```

## 6. Query the System

```bash
# CLI query
legal-rag query "What are the main allegations in the complaint?"

# With filters
legal-rag query "Timeline of events" --case-id case_1

# Start web interface
legal-rag web

# Start API server
legal-rag api
```

## 7. Access Interfaces

- **Web UI**: http://localhost:8501 (after `legal-rag web`)
- **API**: http://localhost:8000 (after `legal-rag api`)
- **API Docs**: http://localhost:8000/docs

## Tips

- Use `legal-rag status` to check system health
- Notebooks are in `notebooks/` for exploration
- Your documents can stay in their original location - just point ingestion there

