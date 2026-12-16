# MedCompare-AI: An Evidence-Based Medication Comparison & Explanation Assistant

**Type:** Data Science Capstone / Portfolio Project
**Author:** [Your Name]
**Domain:** Healthcare NLP, Retrieval-Augmented Generation, Knowledge Graphs
**Status:** Proposal / In Development

---

## 1. Problem Statement

Patients routinely face medication decisions they are not equipped to evaluate on their own. A healthcare provider may present two treatment options ("You can take either Drug A or Drug B"), or a patient may simply be prescribed a new medication and want to understand it before their next appointment. In both cases, patients turn to the internet — and run into three consistent problems:

1. **Inaccessible medical jargon.** Official drug labels (FDA-approved prescribing information) are written for clinicians and pharmacists, using pharmacological terminology that is difficult for a layperson to parse without a medical background.
2. **Unreliable, fragmented search results.** General web searches surface forum anecdotes, SEO-driven content, and conflicting advice, often creating unnecessary anxiety rather than clarity.
3. **No structured way to compare or contextualize.** Existing health portals (Drugs.com, WebMD, GoodRx) present facts about drugs in isolation. There is no clean, side-by-side comparison of side effects, dosing, interactions, and lifestyle impact — and no systematic way to see how a drug relates to others like it.

Patients must always consult their doctor before making a final decision, but they currently lack an **objective, evidence-based tool** to prepare for that conversation — one that helps them understand their options and interactions ahead of time, using authoritative data rather than crowdsourced anecdotes.

---

## 2. Project Goal

Build **MedCompare-AI**, a deployable, full-stack application that lets a user:

- Look up any medication and get a plain-language explanation of what it does, how it's taken, and what to watch out for.
- Compare any two medications side by side across clinically relevant dimensions.
- Explore how a given drug interacts with other medications or conditions.
- Leave the interaction with a short list of **personalized questions to ask their doctor**, based on the actual differences between their options.

The system is explicitly educational — it never recommends a "better" drug or a course of action, and every claim it makes is traceable back to an authoritative source for the selected region (FDA labels for the US; registry metadata plus INN-level clinical content for India, with explicit regional disclaimers).

**Regional scope:** MedCompare-AI supports two regions from the start — **United States** and **India** — with a shared canonical layer (INN/ATC normalization) bridging local brand names (e.g., Tylenol vs. Crocin, acetaminophen vs. paracetamol) to international generic identifiers.

---

## 3. Scope

### 3.1 Core Features

| Feature | Description |
|---|---|
| **Drug Explainer** | Given a single drug name, return a structured, plain-language summary: what it treats, how to take it, common side effects, key warnings. |
| **Drug Comparator** | Given two drug names, return a structured side-by-side comparison table plus a "key differences" summary and generated doctor-questions. |
| **Interaction Explorer** | Given a drug, surface other drugs/conditions it's known to interact with, using a graph built from label data. |
| **Similarity Explorer (stretch)** | Given a drug, surface other drugs with a similar side-effect or mechanism profile, using unsupervised clustering over embeddings. |

### 3.2 Regional Coverage (Asymmetric by Design)

India and the US differ fundamentally in what public regulatory data is available. The project treats them as **separate regional modules** connected by a shared INN canonical layer — not as a single uniform database.

| Dimension | United States | India |
|---|---|---|
| Authoritative catalog | OpenFDA + RxNorm (optional) | [ABDM National Drug Registry](https://drugregistry.abdm.gov.in) (CDSCO-backed; sandbox: `drugregistrysbx.abdm.gov.in`) + [CDCI flat files](https://www.scribd.com/document/875008055/CommonDrugCodesForIndia-ReleaseNotes-20240715) (2024) |
| Full prescribing label text | OpenFDA — rich, structured, ~100K+ labels | **No public bulk equivalent**; CDSCO publishes only scattered PDFs |
| Brand names | Tylenol, Advil | Crocin, Calpol, Dolo |
| Generic bridge | USAN (acetaminophen) | INN (paracetamol) — same molecule, different preferred names |

**US module (deep):** Full OpenFDA label ingestion, NLP pipeline, interaction graph, and chunk embeddings. RAG answers cite FDA label sections.

**India module (catalog-first, clinically grounded at generic level):** Ingest ABDM registry + CDCI for brand → generic → substance mapping. User searches "Dolo 650" → resolve to paracetamol 650 mg. Clinical explain/compare/interactions use **INN-level content** sourced from:
1. Primary: FDA label text for matching INN (with disclaimer: *"Information based on international generic labeling; verify Indian formulation with your doctor"*)
2. Supplementary: National Formulary of India (NFI PDF) chunks for India-specific context where available
3. Optional: third-party APIs (e.g., DrugSetu) for structured composition fields, clearly labeled as non-government sources

**Cross-region feature:** "Show US equivalent" maps Indian generic (paracetamol) → US name (acetaminophen) via INN/RxNorm synonyms. Comparator works **within region** by default; cross-region compare is generic-level only.

### 3.3 Explicit Non-Goals (to keep scope honest and defensible)

- This is **not** a diagnostic or prescriptive tool. It never tells a user which drug to take.
- It does not handle personalized dosing based on a user's individual health profile (age, weight, comorbidities) — that requires clinical oversight beyond this project's scope.
- It does not claim FDA-grade label coverage for Indian brands; India is **brand/catalog resolution + generic-level clinical grounding**, not a clone of the US label pipeline.
- It is not intended for real clinical use; it is a portfolio/capstone-grade research and engineering project demonstrating applied data science and ML systems design.

---

## 4. Data

### 4.1 United States — OpenFDA

**Source:** [OpenFDA Drug Label API](https://open.fda.gov/apis/drug/label/) — the full public corpus of FDA-approved structured product labels (~100,000+ labels).

**Fields extracted per drug:**
- `brand_name`, `generic_name`, `manufacturer_name`
- `indications_and_usage`
- `dosage_and_administration`
- `adverse_reactions`
- `warnings_and_cautions`
- `drug_interactions`
- `contraindications`

**Planned US pipeline work:**
1. Bulk ingestion of the full label corpus (not a hand-picked subset).
2. Cleaning (HTML/markup stripping, deduplication of brand/generic variants).
3. **NLP-based structured extraction** (detailed below) — converting free text into structured fields.
4. Construction of a **drug relationship graph** (drug–drug interactions, drug–condition links) from the extracted structured data.
5. Chunking and embedding of label text for retrieval, with metadata tagging per chunk.

This is the part of the project that differentiates it as a *data science* project rather than a RAG tutorial: the value isn't in ingesting more rows, it's in turning unstructured clinical text into structured, queryable knowledge.

### 4.2 India — ABDM, CDCI & INN Bridge

**Sources:**
- **[ABDM National Drug Registry](https://drugregistry.abdm.gov.in)** — CDSCO-backed catalog of ~123K Indian drug brands (sandbox API: `drugregistrysbx.abdm.gov.in` for development).
- **[CDCI flat files](https://www.scribd.com/document/875008055/CommonDrugCodesForIndia-ReleaseNotes-20240715)** (2024) — Common Drug Codes for India; brand/generic/substance mappings and ATC codes.

**India does not have a public bulk label corpus equivalent to OpenFDA.** CDSCO publishes scattered PDFs, not a structured API. The India module therefore focuses on **catalog resolution** (brand → generic → substance) and grounds clinical content at the **INN level** using US FDA generic labels plus optional India-specific supplements (NFI).

**INN canonical bridge:** A shared normalization layer maps regional generic names to International Nonproprietary Names (INN). Example: paracetamol (India) ↔ acetaminophen (US) — same molecule, different regional preferred names. Built from RxNorm synonyms, CDCI substance codes, and manual overrides for common Indian brands (Dolo → paracetamol, Crocin → paracetamol).

**Shared schema (`DrugRecord`):**
```
{ region, brand_name, generic_name, inn, atc_code?, external_ids }
```

Resolvers perform fuzzy brand search per region and return a canonical drug ID usable across features.

### 4.3 NLP Pipeline (Detailed)

"Structured extraction" is really three distinct NLP tasks, each worth naming explicitly since they demonstrate different skills:

| Task | What it does | Approach |
|---|---|---|
| **Named Entity Recognition (NER)** | Identify spans of text that are drug names, dosage amounts/units, side-effect terms, and interacting substances within raw label sentences. | Pretrained biomedical NER model (e.g., `scispacy`, `en_ner_bc5cdr_md`, or a BioBERT/BioLinkBERT-based token classifier). No training from scratch needed — fine-tuning or off-the-shelf inference is enough to demonstrate applied NLP. |
| **Relation Extraction** | Go beyond spotting entities to extracting the *relationship* between them — e.g., linking "Drug X" and "Drug Y" with a relation like "increases risk of" or "should not be combined with." This is what actually populates the interaction graph edges (not just nodes). | Rule-based patterns over NER output as a baseline, with an LLM-assisted labeling pass (validated by spot-checking) to handle more complex sentence structures. |
| **Text Classification** *(deferred — stretch)* | Classify individual sentences/spans within a label into a category — dosage instruction, warning, side effect, contraindication. | OpenFDA already provides section fields (`adverse_reactions`, etc.), so this is low ROI early. Deferred unless chunk quality problems appear with messy India text or mis-tagged chunks. |
| **Semantic Search (Embeddings)** | The retrieval half of RAG — embedding label chunks so semantically related content can be retrieved even without exact keyword overlap. | BioLinkBERT embeddings, benchmarked against a general-purpose baseline (see Section 7). |

The NER and relation-extraction outputs feed directly into the structured database and interaction graph (Section 5); the embeddings power retrieval. Together these form a genuine NLP pipeline rather than a single "extraction" black box — and each stage is independently evaluable, which matters for Section 7. Text classification (Phase 9 stretch) can be added later if section metadata proves insufficient.

---

## 5. System Architecture

```
  ┌─────────────────────┐     ┌─────────────────────┐
  │  OpenFDA Labels (US) │     │  ABDM + CDCI (India) │
  └──────────┬──────────┘     └──────────┬──────────┘
             │                           │
             └───────────┬───────────────┘
                         │
              ┌──────────▼──────────┐
              │   Region Router &    │
              │   Drug Resolvers     │
              │  (fuzzy brand search)│
              └──────────┬──────────┘
                         │
              ┌──────────▼──────────┐
              │  INN / ATC Canonical │
              │       Layer          │
              └──────────┬──────────┘
                         │
         ┌───────────────┼───────────────┐
         │               │               │
┌────────▼────────┐      │      ┌────────▼────────┐
│  US: Ingestion  │      │      │  IN: Registry   │
│  & Cleaning     │      │      │  Normalization  │
└────────┬────────┘      │      └────────┬────────┘
         │               │               │
┌────────▼────────┐      │               │
│  NLP Pipeline:  │      │               │
│  NER → Relation │      │               │
│  Extraction     │      │               │
└────────┬────────┘      │               │
         │               │               │
┌────────▼────────┐ ┌────▼────┐ ┌────────▼────────┐
│  Structured DB  │ │ Chunking│ │  Vector DB      │
│  (Postgres) +   │ │ + Embed │ │  (Qdrant)       │
│  Interaction    │ │(BioLink │ │  INN-tagged     │
│  Graph          │ │ BERT)   │ │  chunks         │
└────────┬────────┘ └────┬────┘ └────────┬────────┘
         │               │               │
         └───────────────┼───────────────┘
                         │
              ┌──────────▼──────────┐
              │   FastAPI Backend    │
              │  /explain?region=    │
              │  /compare?region=    │
              │  /interactions?region│
              └──────────┬──────────┘
                         │
              ┌──────────▼──────────┐
              │  Frontend (Streamlit  │
              │  or React) — Region   │
              │  toggle: India | US   │
              └───────────────────────┘
```

**Query flow (India example):** User searches "Dolo 650" → Region Router selects IN resolver → resolves to paracetamol (INN) → retrieves INN-tagged clinical chunks (primarily from FDA generic labels) → returns response with India registry metadata + regional disclaimer.

---

## 6. Prompting & Safety Guardrails

All LLM responses are generated strictly from retrieved context for the selected region, never from model prior knowledge. Core rules enforced at the prompt level:

- Every response opens with an educational-use disclaimer; India responses additionally include a regional disclaimer (*"Information based on international generic labeling; verify Indian formulation with your doctor"*).
- The model is explicitly instructed never to state that one drug is "better" or recommend a course of action.
- If retrieved context doesn't support an answer, the model must say so rather than infer or guess.
- Output is returned in a fixed structured format (comparison table, key differences, doctor questions) to keep responses consistent and auditable.
- Source attribution differs by region: FDA label ID for US; registry ID + INN sources for India.

---

## 7. Evaluation Plan

Rather than asserting an accuracy number, the project includes a real evaluation methodology:

1. **Hand-labeled test set:** 30–50 queries **split by region** (e.g., 25 US + 25 IN brand lookups), with manually verified ground-truth answers (side effects, dosing, interactions).
2. **Retrieval evaluation:** Precision@k / Recall@k — did the retriever surface the chunks needed to answer correctly? Reported **separately for US and India**.
3. **Generation faithfulness evaluation:** Scored separately from retrieval — did the model's answer match the ground truth and avoid unsupported claims?
4. **Cross-name resolution accuracy (India):** Does "Dolo" correctly resolve to paracetamol? Tracked as a distinct metric.
5. **Embedding model comparison:** BioLinkBERT vs. a general-purpose embedding model (e.g., MiniLM), benchmarked on the same retrieval task, to justify the domain-specific model choice with evidence rather than assumption.

Reporting retrieval accuracy and generation faithfulness *separately* demonstrates an understanding of where RAG systems typically fail — a stronger signal than a single blended accuracy claim.

---

## 8. Tech Stack

| Layer | Tool |
|---|---|
| Data sources (US) | OpenFDA API |
| Data sources (India) | ABDM Drug Registry API, CDCI flat files |
| Canonical layer | INN/ATC normalization (RxNorm synonyms + manual overrides) |
| NER | scispacy / BioBERT-based token classifier |
| Relation extraction | Rule-based + LLM-assisted labeling (validated) |
| Text classification | Deferred to stretch (Phase 9) |
| Structured storage | PostgreSQL |
| Graph relationships | NetworkX (or Neo4j for a managed graph DB) |
| Embeddings | BioLinkBERT (benchmarked against a general baseline) |
| Vector store | Qdrant (or ChromaDB for local dev) |
| Orchestration | LangChain or a lightweight custom RAG pipeline |
| Backend | FastAPI |
| Frontend | Streamlit (MVP) → React (stretch) |
| Deployment | Docker Compose; hosted on Render / Fly.io / AWS |
| CI/CD (stretch) | GitHub Actions for automated tests |

---

## 9. Deliverables

- A deployed, publicly accessible web application.
- A public GitHub repository with clean structure, documentation, and a written eval report.
- A structured dataset / knowledge graph derived from OpenFDA labels and India registry data (a reusable artifact in its own right).
- Region-aware drug resolution (`/resolve?region=IN&q=dolo` → canonical paracetamol ID).
- A short write-up (blog post or README section) covering methodology, evaluation results, and design tradeoffs — useful both for the resume and for interview discussion.

---

## 10. Suggested Resume Framing

**Project Title:** MedCompare-AI — Cross-Region Medication Comparison System (US FDA + India CDSCO-aligned Registry)

**Sample bullets:**
- Built a region-aware RAG system over OpenFDA (~100K labels) and India's ABDM National Drug Registry (~123K brands), with INN/ATC normalization bridging US and Indian nomenclature.
- Designed a multi-stage biomedical NLP pipeline (NER, relation extraction) converting unstructured label text into a queryable interaction graph; evaluated retrieval (P@k, R@k) and generation faithfulness separately on a hand-labeled set.
- Implemented prompt-level safety guardrails and source attribution for educational-only outputs; deployed FastAPI + vector DB + frontend via Docker.

---

## 11. Timeline (Suggested, ~12–16 weeks)

| Phase | Duration | Focus |
|---|---|---|
| 0 | Week 0 | Foundations (RAG, embeddings, REST APIs) |
| 1A | Week 1 | US: OpenFDA paginated ingestion → raw JSON store |
| 1B | Week 1–2 | India: ABDM sandbox API + CDCI flat files → brand/generic tables |
| 1.5 | Week 2–3 | Region model, INN canonical layer, drug resolvers |
| 2 | Week 3–4 | Cleaning, chunking, metadata (both regions); **Week 4 milestone: Streamlit MVP — US explain + India brand lookup** |
| 3 | Week 5–7 | NLP structured extraction (US-primary: NER + relation extraction) |
| 4 | Week 7–8 | Embeddings & vector search (BioLinkBERT vs MiniLM benchmark) |
| 5 | Week 8–9 | Knowledge graph (US brand/generic + INN-level India edges) |
| 6 | Week 9–10 | Evaluation harness (per-region P@k, R@k, faithfulness) |
| 7 | Week 10–12 | RAG + FastAPI (`/explain`, `/compare`, `/interactions` with `region` param) |
| 8 | Week 12–14 | Docker Compose deployment (Render/Fly.io) |
| 9 | Week 14–16 | Stretch: similarity explorer, React UI, Neo4j, text classification, NFI ingestion |

**MVP cut line (if time runs short):** Region toggle, explain, compare (2 drugs), basic interactions, US full pipeline + India brand resolution, 20+ eval queries with numbers, live deployed URL.

---

*Disclaimer: MedCompare-AI is an educational tool and is not intended to provide medical advice, diagnosis, or treatment recommendations. Users should always consult a licensed healthcare provider before making medical decisions.*
