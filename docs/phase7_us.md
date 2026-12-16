# Phase 7: US API and RAG

## Status

The US-only Phase 7 backend is implemented. It uses the existing US resolver, local MiniLM vector index, and NetworkX-derived interaction graph. A Gemini API key is deliberately not included in the repository.

## Endpoints

All endpoints are POST endpoints below `/api/v1`:

| Endpoint | Request body | Result |
|---|---|---|
| `/explain` | `{ "drug_name": "...", "section": "..." }` | Resolves a US drug, retrieves label excerpts, and produces an FDA-grounded explanation. `section` is optional. |
| `/compare` | `{ "drug_a": "...", "drug_b": "..." }` | Resolves both US drugs, retrieves product-scoped excerpts, and produces a cited comparison. |
| `/interactions` | `{ "drug_name": "..." }` or `{ "drug_a": "...", "drug_b": "..." }` | Reads the extracted US interaction graph and produces a grounded summary. |
| `/health` | none | Reports vector-index and graph counts. |

Responses include the retrieved chunk IDs, text, sections, and similarity scores (where applicable). The LLM is instructed to cite chunk IDs after factual statements.

## Free LLM configuration

The default model is `gemini-3.5-flash`, intended for the Gemini API free tier. No card or paid quota should be enabled if the project must never incur charges; free-tier limits and availability are controlled by Google and can change.

1. If `.env` does not yet exist, copy `.env.example` to `.env`.
2. Leave the other settings as they are and paste the key only here:

```dotenv
GEMINI_API_KEY=
LLM_MODEL_NAME=gemini-3.5-flash
```

3. Start the API with `python scripts/run_api.py`.
4. Open `http://localhost:8000/docs` to try the generated OpenAPI interface.

`.env` is ignored by Git. Never put an actual key in `.env.example`, source code, documentation, or a commit.

Without `GEMINI_API_KEY`, the answer-generation endpoints return HTTP 503 with an explicit setup message. They never return a pretend AI answer. The health endpoint remains available and reports `llm_configured: false`.

## Grounding and safety contract

The system supplies the LLM only with retrieved OpenFDA excerpts or graph relations. The prompt requires it to:

- make no claims beyond that context;
- identify missing evidence instead of guessing;
- avoid treatment recommendations and "better drug" claims;
- include an educational-use / healthcare-professional disclaimer; and
- cite only chunk IDs supplied in the context.

Google Search grounding is intentionally not enabled: FDA label chunks are the auditable evidence source for this project.

## Verification still required after adding a key

Run representative explain, compare, and interaction requests, save their chunk IDs and answers to `data/evaluation/us/faithfulness_cases.jsonl`, then run `python scripts/evaluate_faithfulness.py`. This validates model output against the retrieved FDA evidence; an API response alone is not proof of faithfulness.
