# MedCompare-AI Context & Architecture Summary

## 1. Project Overview & Architecture
MedCompare-AI is a dual-region medical intelligence & drug comparison platform (United States & India).
Because regulatory data landscapes differ significantly between regions, the architecture employs an **Asymmetric Content Strategy**:
- **US (OpenFDA)**: Full drug labels, rich textual NLP, section metadata (`adverse_reactions`, `warnings`, `drug_interactions`), and full RAG chunks.
- **India (ABDM / CDCI)**: High-density brand registry (~123k items) with brand → generic/INN mapping. Grounding for clinical content is performed at the INN (International Nonproprietary Name) level linked to generic clinical datasets.

---

## 2. Core Schema & Canonical Layer Data Model
### `DrugRecord` Schema
```json
{
  "drug_id": "us_advil | in_dolo_650",
  "region": "US | IN",
  "brand_name": "Advil | Dolo 650",
  "generic_name": "ibuprofen | paracetamol",
  "inn": "ibuprofen | paracetamol",
  "atc_code": "M01AE01",
  "manufacturer": "Pfizer | Micro Labs",
  "source": "openfda | abdm | cdci",
  "external_ids": {
    "set_id": "...",
    "cdci_code": "...",
    "abdm_code": "..."
  }
}
```

---

## 3. Directory & Package Structure
```
Medicompare/
├── MedCompare-AI_Phases_and_Technique_Rationale.md
├── MedCompare-AI_Problem_Statement.md
├── requirements.txt
├── .env.example
├── PROJECT_CONTEXT.md                <-- (This AI Context file)
└── src/
    └── medcompare/
        ├── __init__.py
        ├── config.py                  <-- Pydantic / Env settings
        ├── ingestion/
        │   ├── __init__.py
        │   ├── http_client.py         <-- Rate-limiting, retry, pagination handler
        │   ├── openfda.py             <-- Phase 1A US OpenFDA label ingestor
        │   ├── abdm.py                <-- Phase 1B IN ABDM Drug Registry sandbox ingestor
        │   └── cdci.py                <-- Phase 1B IN CDCI flat file TSV parser
        └── canonical/
            ├── __init__.py
            ├── models.py              <-- Canonical DrugRecord data classes
            ├── normalize.py           <-- INN normalization (paracetamol ↔ acetaminophen)
            └── resolver.py            <-- Fuzzy brand matcher & regional drug entity resolver
```

---

## 4. Phase Status Summary

### Completed
- **Phase 0**: Conceptual groundwork & architecture defined.
- **Phase 1A**: OpenFDA API Ingestor (`openfda.py`) with pagination and JSONL logging.
- **Phase 1B**: ABDM Sandbox Ingestor (`abdm.py`) & CDCI Flat File parser (`cdci.py`) for India brand registry.
- **Phase 1.5**: Regional drug resolver, `DrugRecord` canonical models, INN dictionary normalization, fuzzy string brand matching, and resolution CLI script (`resolve_drug.py`).
- **Phase 2**: US label cleaning, section-aware chunking, and metadata tagging.
- **Phase 3**: US entity/relation extraction pipeline.
- **Phase 4**: Local persistent vector index. The evaluated default is `all-MiniLM-L6-v2`.
- **Phase 5**: US interaction knowledge graph.
- **Phase 6 (retrieval)**: US retrieval benchmark and review-based faithfulness evaluation assets.
- **Phase 7 (US API)**: FastAPI `/api/v1/explain`, `/api/v1/compare`, and `/api/v1/interactions` endpoints with FDA-context-only prompts, source chunks, and Gemini free-tier configuration. See `docs/phase7_us.md`.

### Remaining Phases
- **Phase 6 (ongoing)**: Expand the hand-labelled US retrieval set and run faithfulness review on generated answers after a key is configured.
- **Phase 8**: Streamlit MVP and Docker deployment.
- **India expansion**: The current API and persisted artifacts are US-only; the original dual-region plan remains future work.
