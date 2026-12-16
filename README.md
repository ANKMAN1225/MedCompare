<div align="center">

# MedCompare

**Clinical drug information, side-by-side comparisons, and interaction checks — grounded in OpenFDA labels.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/tests-49%20passing-brightgreen.svg)](#testing--evaluation)

</div>

---

## Overview

MedCompare translates dense FDA drug labels into plain, structured explanations using Retrieval-Augmented Generation (RAG) and a biomedical knowledge graph. Every response is strictly grounded in retrieved OpenFDA excerpts, protected by input/output guardrails, and backed by an automated LLM-as-judge evaluation pipeline.

### Core Capabilities

| Feature | Endpoint | Description |
|---|---|---|
| **Drug Monograph** | `POST /api/v1/explain` | Plain-English summary of uses, dosage, side effects, and warnings (optionally scoped to a label section). |
| **Side-by-Side Compare** | `POST /api/v1/compare` | Neutral comparison of two medications across clinical uses, safety, and key differences. |
| **Interaction Check** | `POST /api/v1/interactions` | Knowledge-graph lookup for single-drug or drug-pair interactions and shortest paths. |
| **Typeahead Search** | `GET /api/v1/search/drugs` | Fast prefix & fuzzy resolution across brand, generic, and INN names. |
| **Health & Readiness** | `GET /api/v1/health` | Reports LLM configuration, vector store count, graph size, and catalog count. |

---

## Architecture

```text
User / Web UI (DOMPurify + Marked)
        │
        ▼
FastAPI Backend (CORS + Input Guardrails + TTL Cache)
        ├──► DrugResolver          ──► Deduplicated Brand / Generic / INN Index
        ├──► Vector Store          ──► ChromaDB (local) or Pooled AWS RDS pgvector
        ├──► Knowledge Graph       ──► NetworkX MultiDiGraph (drug interactions)
        └──► Gemini LLM Client     ──► Grounded Prompts + Output Safety Guardrails
```

---

## Quick Start

### 1. Install
```bash
git clone https://github.com/ANKMAN1225/MedCompare.git
cd MedCompare
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure
```bash
cp .env.example .env
```
Add your `GEMINI_API_KEY` in `.env` (and `PGVECTOR_*` credentials if connecting to AWS RDS `pgvector` instead of local ChromaDB).

### 3. Run
```bash
python scripts/run_api.py
```
- **Web UI:** http://localhost:8000
- **API Docs (Swagger):** http://localhost:8000/docs

---

## Testing & Evaluation

```bash
# Run unit & API test suite
pytest

# Benchmark retrieval models (Recall@k, MRR)
python scripts/evaluate_retrieval.py

# Run automated LLM-as-judge faithfulness & guardrail checks
python scripts/evaluate_faithfulness.py --auto --drugs Ibuprofen Acetaminophen Aspirin
```

---

## Project Structure

```text
├── src/medcompare/
│   ├── api/            # FastAPI app, routers, schemas, and static web UI
│   ├── canonical/      # Brand/generic/INN normalization and resolver
│   ├── cleaning/       # FDA label HTML cleaning and section-aware chunking
│   ├── embeddings/     # SentenceTransformer wrapper with fallback
│   ├── evaluation/     # Retrieval metrics & automated LLM faithfulness judge
│   ├── graph/          # NetworkX knowledge graph builder & query engine
│   ├── ingestion/      # OpenFDA, ABDM, and CDCI data ingestors
│   ├── nlp/            # Biomedical NER and interaction relation extraction
│   ├── rag/            # RAG orchestration, guardrails, TTL cache, Gemini client
│   └── vector_store/   # Local ChromaDB and pooled AWS RDS pgvector stores
├── scripts/            # CLI scripts for ingestion, indexing, evals, and serving
├── tests/              # Unit, guardrail, evaluation, and FastAPI tests
└── docs/               # Architecture and phase design notes
```

> **Disclaimer:** MedCompare is an informational and educational tool. It is not a substitute for professional medical advice, diagnosis, or treatment.
