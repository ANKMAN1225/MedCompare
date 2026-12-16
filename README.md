# MedCompare

AI-powered drug information, side-by-side comparison, and interaction explorer grounded in OpenFDA drug labels and an extracted clinical knowledge graph.

## Architecture

- **Canonical Resolver (`medcompare.canonical`)**: Deduplicated brand/generic/INN normalization and fast prefix/fuzzy resolution.
- **Ingestion & Cleaning (`medcompare.ingestion`, `medcompare.cleaning`)**: OpenFDA label ingestion, HTML stripping, and section-aware chunking.
- **NLP & Knowledge Graph (`medcompare.nlp`, `medcompare.graph`)**: Biomedical entity/relation extraction and NetworkX `MultiDiGraph` interaction queries.
- **Vector Store (`medcompare.vector_store`)**: Local ChromaDB (`LocalVectorStore`) or thread-safe pooled AWS RDS PostgreSQL + `pgvector` (`PgVectorStore`).
- **RAG Engine & Guardrails (`medcompare.rag`)**: Section-aware retrieval, input sanitization, zero-evidence guardrails, output safety-note enforcement, and bounded TTL caching.
- **API & Web UI (`medcompare.api`)**: FastAPI backend serving `/api/v1/health`, `/api/v1/search/drugs`, `/api/v1/explain`, `/api/v1/compare`, `/api/v1/interactions`, and a static UI with DOMPurify XSS sanitization.

## Quick Start

1. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
   pip install -e ".[dev]"
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY` in `.env` (and `PGVECTOR_*` if using AWS RDS pgvector instead of local ChromaDB).

3. **Run the API server**
   ```bash
   python scripts/run_api.py
   ```
   Open `http://localhost:8000` (or `http://localhost:8000/docs` for OpenAPI).

## Evaluation & Testing

- **Run unit & API tests:**
  ```bash
  pytest
  ```
- **Run retrieval benchmark:**
  ```bash
  python scripts/evaluate_retrieval.py
  ```
- **Run automated LLM-as-judge faithfulness evaluation:**
  ```bash
  python scripts/evaluate_faithfulness.py --auto --drugs Ibuprofen Acetaminophen Aspirin
  ```
