# MedCompare-AI: Project Phases & Technique Rationale

This document breaks the project into learning-sized phases and explains, for each phase, **what technique/algorithm is used and why that one specifically** — so you understand the reasoning before you ask an AI agent to help you code it.

---

## Phase 0: Foundations (Before You Touch Data)

**What to learn:**
- What RAG (Retrieval-Augmented Generation) is and why it exists (LLMs hallucinate facts; grounding them in retrieved documents reduces this).
- Basics of embeddings — what a vector representation of text is, and why "similar meaning → nearby vectors" is useful.
- REST APIs — how to call one, read JSON responses (needed for OpenFDA and ABDM).

**Why this comes first:** Every later phase assumes you understand these three ideas at a conceptual level. You don't need to code anything yet — just understand the shape of the problem.

---

## Phase 1: Dual Ingestion Adapters

This phase has two parallel tracks — one per region — because the data sources, formats, and what you can extract from them are fundamentally different.

### 1A. United States — OpenFDA API

**Technique:** Paginated REST API ingestion + JSON parsing.

**Why:** OpenFDA returns data in pages (typically ~100 records per call) rather than one giant dump, because that keeps their servers stable. You need to learn pagination handling — looping through pages until you've pulled the full corpus — since this is a standard pattern for *any* real-world API, not just this project.

**Why OpenFDA specifically and not scraping Drugs.com/WebMD:** It's the official, structured, license-free source. Scraping consumer health sites raises data-quality issues (inconsistent formatting) and terms-of-service concerns. Using an official government API is also a better resume story — "used authoritative regulatory data" sounds more credible than "scraped a health website."

**What you'll build:** A script that pulls the full label corpus and saves it as raw JSON/CSV, with basic error handling (rate limits, missing fields).

### 1B. India — ABDM Registry + CDCI Flat Files

**Technique:** REST API ingestion (ABDM sandbox) + flat-file parsing (CDCI CSV/TSV).

**Why ABDM:** India's [ABDM National Drug Registry](https://drugregistry.abdm.gov.in) is the CDSCO-backed authoritative catalog of Indian drug brands (~123K entries). It provides brand names, generic composition, manufacturer, and substance codes — exactly what's needed for brand → generic resolution. The sandbox API (`drugregistrysbx.abdm.gov.in`) is available for development without production credentials.

**Why CDCI in addition to ABDM:** The [Common Drug Codes for India (CDCI)](https://www.scribd.com/document/875008055/CommonDrugCodesForIndia-ReleaseNotes-20240715) flat files (2024 release) provide standardized brand/generic/substance mappings and ATC codes. CDCI complements ABDM by offering a bulk, offline-friendly dataset and cross-referencing substance identifiers — useful when the ABDM API is unavailable or for validation.

**Why not scrape CDSCO PDFs or private APIs as primary sources:** India has no public bulk label corpus equivalent to OpenFDA. CDSCO publishes scattered PDFs, not a structured API. Private APIs (e.g., DrugSetu) exist but are not government sources and should only supplement, not replace, the official registry. Being honest about this data gap is part of the project's design — India is catalog resolution + INN-level clinical grounding, not a clone of the US pipeline.

**What you'll build:** Two raw datasets — ABDM registry records and CDCI parsed tables — with ingestion logs. Deliverable: brand/generic/substance tables ready for the canonical layer in Phase 1.5.

---

## Phase 1.5: Region Model & Canonical Layer

**Technique:** Shared schema design + fuzzy string matching resolvers + INN normalization map.

**Why this phase exists:** Dual-region support isn't just "add another data source" — it requires a **region-aware identity layer** that connects local brand names to international generic identifiers. Without it, "Dolo 650" (India) and "Tylenol" (US) live in separate silos with no way to ground clinical content consistently.

**Why a shared `DrugRecord` schema:** Every downstream feature (explain, compare, interactions) needs to know: which region the user is in, what brand they searched, what generic/INN it maps to, and what external IDs link back to source records. A single schema (`{ region, brand_name, generic_name, inn, atc_code?, external_ids }`) keeps the API and database consistent.

**Why fuzzy brand search per region:** Users type "dolo", "Dolo 650", or "DOLO" — exact matching fails. Fuzzy search (e.g., rapidfuzz, trigram similarity) over the regional brand catalog handles typos and partial names. Each region has its own resolver because brand names don't overlap (Crocin vs. Tylenol).

**Why INN normalization (paracetamol ↔ acetaminophen):** The same molecule has different preferred names in different regions. INN (International Nonproprietary Name) is the bridge. Built from RxNorm synonyms, CDCI substance codes, and manual overrides for common Indian brands. This lets India clinical content be retrieved at the INN level even when the source text uses USAN names.

**What you'll build:** `/resolve?region=IN&q=dolo` returns a canonical drug ID with INN, generic name, and registry metadata. Resolvers for both US (OpenFDA brand/generic) and IN (ABDM/CDCI brand).

---

## Asymmetric Regional Content Strategy

Before Phase 2, understand **why India ≠ clone of US pipeline** — this is a core design decision, not a shortcut.

| Aspect | United States | India |
|---|---|---|
| Data depth | Full FDA label text (~100K labels) | Registry metadata only (~123K brands) |
| NLP pipeline | Full NER + relation extraction on label sentences | Relations at generic/INN level only |
| RAG content | FDA label chunks with section metadata | INN-tagged chunks from FDA generic labels + optional NFI |
| Interaction graph | Brand + generic nodes from extracted relations | Brand → generic edges from registry; interactions at INN level |
| Disclaimers | Standard educational disclaimer | Additional regional disclaimer on every response |

**Why not pretend India has FDA-grade labels?** Interviewers and users will ask. The honest answer: drug regulatory data is national. India now has the ABDM Drug Registry for identity, but not a public label corpus like OpenFDA. The system separates **catalog resolution** (region-specific) from **clinical content** (INN-level, with explicit disclaimers) instead of faking uniform coverage.

**Why thin RAG on US labels first, then enrich:** A working demo at Week 4 (US explain + India brand lookup) is worth more than a perfect NLP pipeline with no user-visible output. Start with cleaned OpenFDA sections for US RAG, add NER/graph enrichment in Phase 3, and ground India at INN level from the start.

---

## Phase 2: Data Cleaning & Preprocessing (Both Regions)

**Technique:** Text normalization (HTML stripping, whitespace/encoding cleanup) + recursive character text splitting for chunking.

**Why cleaning matters:** FDA label text often contains embedded HTML tags, inconsistent line breaks, and duplicate brand/generic entries. Feeding raw noisy text into any downstream model (embeddings, NER) degrades quality — this is the "garbage in, garbage out" problem, and it's usually 50%+ of real-world DS work, so it's worth doing properly rather than skipping.

**US-specific work:** HTML stripping, deduplication of brand/generic variants, chunking with section metadata (`adverse_reactions`, `drug_interactions`, etc.).

**India-specific work:** Normalize ABDM/CDCI fields (consistent generic name casing, substance code mapping). No full-label chunking yet — India has no label corpus to chunk. Instead, prepare INN-level clinical chunks sourced from matching FDA generic labels.

**Why chunking, and why "recursive character splitting" specifically:** LLMs and embedding models have limited context windows, so you can't embed an entire drug label as one block — you split it into smaller pieces (e.g., ~500 characters). A *recursive* splitter (vs. a naive fixed-length splitter) tries to break on natural boundaries first — paragraphs, then sentences, then words — so you don't cut a sentence in half mid-thought, which would make that chunk less semantically meaningful. This is why it's the default choice in most RAG pipelines (e.g., LangChain's `RecursiveCharacterTextSplitter`).

**Why metadata tagging on each chunk:** Later, when you retrieve chunks, you need to know *which drug*, *which INN*, *which region*, and *which section* (side effects vs. dosage) a chunk came from — otherwise retrieval results are ambiguous. India retrieval filters: brand resolves to INN first, then search INN-tagged chunks.

### Week 4 Vertical-Slice Milestone

**Deliverable:** A working Streamlit MVP with:
- **US:** Drug explain — search a US drug name, get a plain-language summary from cleaned OpenFDA chunks.
- **India:** Brand → generic lookup — search "Dolo 650", see resolved paracetamol 650 mg with registry metadata.
- Region toggle at top of UI (India | United States).

This is intentionally thin — no full NLP pipeline or interaction graph yet — but proves the dual-region architecture works end-to-end before investing in Phase 3 enrichment.

---

## Phase 3: NLP — Structured Extraction (US-Primary)

This phase has two active sub-techniques for the US pipeline, plus a deferred third. Understanding *why they're separate tasks* (not one big "extraction" step) is itself a key learning goal.

**India scope in this phase:** Extract relations only from any available text fields (NFI PDFs, optional third-party APIs). Interaction graph edges for India are at **generic/INN level**, not brand level.

### 3a. Named Entity Recognition (NER)

**Technique:** Pretrained biomedical NER model (e.g., `scispacy`, or a BioBERT/BioLinkBERT-based token classifier).

**Why NER at all:** Free text like *"Do not take with monoamine oxidase inhibitors (MAOIs)"* has no structure a database can query. NER identifies *which words are entities* (drug names, dosage amounts, chemical classes) so you can pull them out as discrete data points.

**Why a domain-specific/biomedical model rather than generic NER (e.g., spaCy's default English model):** Generic NER models are trained to recognize people, places, organizations — not "monoamine oxidase inhibitor" as a drug class. A model pretrained on biomedical text (PubMed abstracts, clinical notes) has already seen this vocabulary and will recognize medical entities far more accurately. This is a case of *transfer learning* — reusing a model trained on a related domain instead of starting from zero.

**Why not train your own NER model from scratch:** Training a NER model from scratch requires thousands of hand-labeled examples. Using a pretrained biomedical model (with optional light fine-tuning on a small labeled sample) gets you 90% of the value for a fraction of the effort — an important practical tradeoff to understand, since "know when NOT to train from scratch" is itself a data science skill.

### 3b. Relation Extraction

**Technique:** Rule-based pattern matching over NER output, optionally supplemented by LLM-assisted labeling (validated by spot-checks).

**Why this is a separate step from NER:** NER tells you *"Drug X"* and *"MAOIs"* are both entities in a sentence — but not *how they relate*. Relation extraction determines the connection between them (e.g., "should not be combined with"). Without this step, you'd have a list of drug names mentioned near each other with no actual relationship data — not useful for building an interaction graph.

**Why rule-based first, not a heavy ML model:** Drug label language is fairly formulaic ("Do not take X with Y," "Concomitant use of X and Y may increase risk of Z"). Simple pattern/rule-based extraction over a small set of known sentence templates can get surprisingly far, and it's explainable (you can point to exactly why a relation was extracted) — important for a healthcare-adjacent project where correctness matters. LLM-assisted labeling is used only to catch more complex/irregular sentences the rules miss, and even then, every LLM-generated relation should be spot-checked, not trusted blindly (this ties back to Phase 6's evaluation).

### 3c. Text Classification *(Deferred — Phase 9 Stretch)*

**Technique:** Lightweight classifier (fine-tuned DistilBERT or a few-shot LLM classifier) to label sentence/section type.

**Why deferred:** OpenFDA already provides structured section fields (`adverse_reactions`, `warnings_and_cautions`, `drug_interactions`, etc.), so a classifier adds low ROI early — the section metadata is sufficient for chunk tagging. This step only becomes worthwhile if chunk quality problems appear with messy India text (NFI PDFs, mis-tagged chunks) or if you ingest sources without pre-structured sections.

**When to revisit:** If evaluation (Phase 6) shows retrieval failures caused by chunks landing in wrong sections, or after NFI full PDF ingestion in Phase 9 stretch.

**Why DistilBERT and not a bigger model like BERT-large (when implemented):** DistilBERT is a distilled (compressed) version of BERT — roughly 40% smaller and faster, with only a small drop in accuracy. For a classification task with a handful of categories, that speed/size tradeoff is worth it, especially if you're processing 100k+ labels — an important lesson in matching model size to task complexity rather than always reaching for the biggest model.

---

## Phase 4: Embeddings & Vector Search

**Technique:** Domain-specific sentence embeddings (BioLinkBERT) stored in a vector database (Qdrant/Chroma), retrieved via cosine similarity search.

**Why embeddings instead of keyword search:** Keyword search (e.g., SQL `LIKE` or Elasticsearch) fails when a user's question doesn't use the exact words in the label — e.g., searching "can I drink alcohol with this" won't keyword-match text that says "avoid alcohol consumption." Embeddings capture *meaning*, not just exact words, so semantically related text is retrieved even without word overlap.

**Why BioLinkBERT over a general-purpose embedding model:** General embedding models (trained mostly on web/news text) don't represent medical terminology well — "hepatotoxicity" and "liver damage" might not be recognized as related concepts. A model pretrained on biomedical literature has already learned these relationships. **This is a claim you should actually test, not assume** — Phase 6 covers benchmarking this choice against a general baseline.

**Regional embedding strategy:** Embed US label chunks with full section metadata. Embed INN-level clinical chunks (from FDA generic labels + optional NFI) tagged with `region`, `inn`, and `section`. India retrieval: brand resolves to INN first (Phase 1.5), then search INN-tagged chunks — the brand name never appears in clinical text, only in registry metadata.

**Why a vector database instead of storing embeddings in a plain list/array:** At scale (100k+ chunks), searching for the nearest vectors via brute-force comparison is slow. Vector databases use approximate nearest neighbor (ANN) indexing (e.g., HNSW) to make similarity search fast even over millions of vectors — this is the standard infrastructure choice once you're past toy-dataset scale.

---

## Phase 5: Knowledge Graph Construction

**Technique:** Graph data structure (NetworkX for prototyping, optionally Neo4j for a production-style graph DB), built from Phase 3b's extracted relations.

**Why a graph instead of just a relational table:** Drug interactions are naturally a network — Drug A relates to Drug B, which relates to Drug C, and you often want to answer questions like "what does this drug interact with, and what do *those* drugs interact with" (multi-hop queries). Relational tables can express this too, but graph traversal is a much more natural and efficient fit for these "connected relationship" questions, and graph algorithms (shortest path, centrality) become available for free.

**Why NetworkX first, not straight to Neo4j:** NetworkX is a Python library — fast to prototype with, good for analysis and visualization during development. Neo4j is a full graph database — better for production querying at scale, but adds infrastructure overhead. Starting with NetworkX lets you validate the graph *logic* cheaply before committing to production infrastructure. Mention Neo4j migration path in the write-up for scale story.

**Regional graph schema:**
- **US:** Brand + generic nodes, interaction edges from Phase 3b relation extraction.
- **India:** Brand → generic edges from ABDM/CDCI registry; interaction edges at INN/generic level (sourced from US-extracted relations).
- Unified schema with `region_scope` on edges so queries stay region-aware.

---

## Phase 6: Evaluation

**Technique:** Separate evaluation of retrieval (Precision@k, Recall@k) and generation (faithfulness scoring against a hand-labeled test set), plus a head-to-head embedding model benchmark.

**Why evaluate retrieval and generation separately, not as one blended score:** These are two different failure modes. If retrieval fails (the right chunk was never found), the LLM cannot possibly generate a correct answer, no matter how good it is — that's a data/search problem. If retrieval succeeds but generation fails (LLM ignores or misreads the retrieved chunk), that's a prompting/model problem. Diagnosing *which* stage is failing tells you what to actually fix — an important debugging principle for any ML pipeline, not just this one.

**Why Precision@k and Recall@k specifically:** Precision@k tells you "of the top-k chunks retrieved, how many were actually relevant" (are you retrieving noise?). Recall@k tells you "of all the relevant chunks that exist, how many did you find in the top-k" (are you missing important information?). Together they give a fuller picture than either alone — a system can have high precision but low recall (retrieves only correct-but-incomplete info) or vice versa.

**Why benchmark BioLinkBERT vs. a general embedding model rather than just asserting BioLinkBERT is better:** This is the difference between a claim and evidence. Running the same retrieval eval with both embedding models and comparing scores turns "I used a domain-specific model because it's supposedly better for medical text" into "I tested this and here's the measured improvement" — a much stronger, defensible statement.

**Per-region evaluation:** 30–50 hand-labeled queries split by region (e.g., 25 US + 25 IN). Report P@k, R@k, and faithfulness **separately for US and India**. Include a **cross-name resolution accuracy** metric for India (e.g., "Dolo" → paracetamol) as a distinct tracked metric alongside retrieval and generation scores.

---

## Phase 7: Backend, API & RAG

**Technique:** FastAPI, exposing separate endpoints (`/explain`, `/compare`, `/interactions`) — all accepting a `region` parameter — plus the RAG generation layer with prompt guardrails.

**Why FastAPI over Flask:** FastAPI has built-in request/response validation (via Pydantic) and automatic interactive API docs — useful both for catching bugs early and for demonstrating you know modern Python API conventions.

**Why separate endpoints per feature instead of one generic `/ask` endpoint:** Each feature needs different logic (comparison needs two drug names and returns a table; interaction lookup needs a graph query, not vector search). Separating endpoints keeps each one simple, testable, and independently documented — a basic API design principle (single responsibility) that's easy to explain in an interview.

**Why `region` on every endpoint:** The Region Router (Phase 1.5) must be invoked before any retrieval or graph query. US endpoints cite FDA label IDs; India endpoints cite registry IDs + INN sources and append the regional disclaimer.

---

## Phase 8: Deployment

**Technique:** Docker Compose (bundling API, vector DB, and frontend as separate containers) deployed to a cloud host (Render/Fly.io/AWS).

**Why containerize at all:** Without containers, "it works on my machine" is a real risk — different Python/library versions between your dev environment and wherever it's deployed can silently break things. Docker packages the exact environment your code needs, so it runs identically anywhere.

**Why separate containers per service (not one giant container):** This mirrors how real production systems are built — each service (API, database, frontend) can be updated, scaled, or restarted independently. It's also just easier to debug: if the vector DB crashes, you know exactly where to look instead of digging through one monolithic process.

---

## Phase 9: Stretch Goals

These are explicitly out of MVP scope but add interview depth if time allows:

| Stretch item | Technique | Why defer |
|---|---|---|
| **Similarity Explorer** | Unsupervised clustering over drug embeddings | Requires stable embedding pipeline + graph first |
| **React frontend** | React SPA replacing Streamlit | Streamlit is sufficient for MVP demo |
| **Neo4j migration** | Production graph DB replacing NetworkX | NetworkX validates logic; Neo4j adds infra overhead |
| **Text classification (3c)** | Fine-tuned DistilBERT section classifier | OpenFDA section fields make this low ROI early |
| **NFI full PDF ingestion** | PDF parsing + chunking for India-specific warnings | India clinical content works at INN level without it |
| **Cross-region compare** | Generic-level comparison across US/IN names | Within-region compare is MVP; cross-region is generic-only |

---

## How to Use This Document

For each phase, spend a day or two just reading/researching the concept (using the "why" explanations above as a starting point, not the full answer — go deeper on your own). Once you feel like you can explain the technique and its tradeoff in your own words, use the teaching-prompt template from earlier to have an AI agent walk you through implementing that specific phase, sub-step by sub-step.
