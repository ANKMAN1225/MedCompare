# MedCompare-AI: Project Phases & Technique Rationale (US-Only)

This document breaks the project into learning-sized phases and explains, for each phase, **what technique/algorithm is used and why that one specifically** — so you understand the reasoning before you ask an AI agent to help you code it. 

*Note: This version of the document has been adapted to focus exclusively on the US OpenFDA data pipeline.*

---

## Phase 0: Foundations (Before You Touch Data)

**What to learn:**
- What RAG (Retrieval-Augmented Generation) is and why it exists (LLMs hallucinate facts; grounding them in retrieved documents reduces this).
- Basics of embeddings — what a vector representation of text is, and why "similar meaning → nearby vectors" is useful.
- REST APIs — how to call one, read JSON responses (needed for OpenFDA).

**Why this comes first:** Every later phase assumes you understand these three ideas at a conceptual level. You don't need to code anything yet — just understand the shape of the problem.

---

## Phase 1: Data Ingestion (OpenFDA API)

**Technique:** Paginated REST API ingestion + JSON parsing.

**Why:** OpenFDA returns data in pages (typically ~100 records per call) rather than one giant dump, because that keeps their servers stable. You need to learn pagination handling — looping through pages until you've pulled the full corpus — since this is a standard pattern for *any* real-world API, not just this project.

**Why OpenFDA specifically and not scraping Drugs.com/WebMD:** It's the official, structured, license-free source. Scraping consumer health sites raises data-quality issues (inconsistent formatting) and terms-of-service concerns. Using an official government API is also a better resume story — "used authoritative regulatory data" sounds more credible than "scraped a health website."

**What you'll build:** A script that pulls the label corpus (filtering for records with both brand and generic names) and saves it as raw JSON/CSV, with basic error handling (rate limits, missing fields).

---

## Phase 1.5: Canonical Drug Layer

**Technique:** Shared schema design + fuzzy string matching resolvers + INN normalization map.

**Why this phase exists:** Users type "tylenol", "Tylenol", or "TYLENOL" — exact matching fails. You need a reliable way to map user search terms to canonical drug identities.

**Why a shared `DrugRecord` schema:** Every downstream feature (explain, compare, interactions) needs to know what brand they searched and what generic/INN it maps to. A single schema (`{ brand_name, generic_name, inn, external_ids }`) keeps the API and database consistent.

**Why INN normalization (paracetamol ↔ acetaminophen):** The same molecule has different preferred names globally. Normalizing USAN (US Adopted Names) to INN (International Nonproprietary Name) ensures you are standardizing on the internationally recognized chemical name, which is useful for future scalability.

**What you'll build:** A resolution layer where searching for a brand name returns a canonical drug ID with INN, generic name, and FDA metadata.

---

## Phase 2: Data Cleaning & Preprocessing

**Technique:** Text normalization (HTML stripping, whitespace/encoding cleanup) + recursive character text splitting for chunking.

**Why cleaning matters:** FDA label text often contains embedded HTML tags, inconsistent line breaks, and duplicate entries. Feeding raw noisy text into any downstream model (embeddings, NER) degrades quality — this is the "garbage in, garbage out" problem, and it's usually 50%+ of real-world DS work, so it's worth doing properly rather than skipping.

**What you'll do:** HTML stripping, deduplication of brand/generic variants, and chunking with section metadata (`adverse_reactions`, `drug_interactions`, etc.).

**Why chunking, and why "recursive character splitting" specifically:** LLMs and embedding models have limited context windows, so you can't embed an entire drug label as one block — you split it into smaller pieces (e.g., ~500 characters). A *recursive* splitter tries to break on natural boundaries first — paragraphs, then sentences, then words — so you don't cut a sentence in half mid-thought.

**Why metadata tagging on each chunk:** Later, when you retrieve chunks, you need to know *which drug*, and *which section* (side effects vs. dosage) a chunk came from — otherwise retrieval results are ambiguous.

### Vertical-Slice Milestone
**Deliverable:** A working Streamlit MVP for Drug Explanation — search a US drug name, get a plain-language summary from cleaned OpenFDA chunks.

---

## Phase 3: NLP — Structured Extraction

This phase has two active sub-techniques. Understanding *why they're separate tasks* (not one big "extraction" step) is itself a key learning goal.

### 3a. Named Entity Recognition (NER)

**Technique:** Pretrained biomedical NER model (e.g., `scispacy`, or a BioBERT/BioLinkBERT-based token classifier).

**Why NER at all:** Free text like *"Do not take with monoamine oxidase inhibitors (MAOIs)"* has no structure a database can query. NER identifies *which words are entities* (drug names, dosage amounts, chemical classes) so you can pull them out as discrete data points.

**Why a domain-specific/biomedical model rather than generic NER:** Generic NER models are trained to recognize people, places, organizations — not "monoamine oxidase inhibitor" as a drug class. A model pretrained on biomedical text has already seen this vocabulary and will recognize medical entities far more accurately. 

**Why not train your own NER model from scratch:** Training a NER model from scratch requires thousands of hand-labeled examples. Using a pretrained biomedical model gets you 90% of the value for a fraction of the effort.

### 3b. Relation Extraction

**Technique:** Rule-based pattern matching over NER output, optionally supplemented by LLM-assisted labeling.

**Why this is a separate step from NER:** NER tells you *"Drug X"* and *"MAOIs"* are both entities in a sentence — but not *how they relate*. Relation extraction determines the connection between them (e.g., "should not be combined with"). Without this step, you have no actual relationship data.

**Why rule-based first, not a heavy ML model:** Drug label language is fairly formulaic. Simple pattern/rule-based extraction over a small set of known sentence templates can get surprisingly far, and it's explainable.

---

## Phase 4: Embeddings & Vector Search

**Technique:** Domain-specific biomedical sentence embeddings (for example, BioLinkBERT or a PubMedBERT sentence-embedding model) stored in a vector database (Qdrant/Chroma), retrieved via cosine similarity search.

**Why embeddings instead of keyword search:** Keyword search fails when a user's question doesn't use the exact words in the label — e.g., searching "can I drink alcohol with this" won't keyword-match text that says "avoid alcohol consumption." Embeddings capture *meaning*, not just exact words.

**Why a biomedical embedding model over a general-purpose embedding model:** General embedding models don't represent medical terminology well — "hepatotoxicity" and "liver damage" might not be recognized as related concepts. A model pretrained on biomedical literature has already learned these relationships. **This is a claim you should actually test, not assume** — Phase 6 covers benchmarking this choice against a general baseline.

**Why a vector database instead of storing embeddings in a plain list/array:** At scale (100k+ chunks), searching for the nearest vectors via brute-force comparison is slow. Vector databases use approximate nearest neighbor (ANN) indexing to make similarity search fast even over millions of vectors.

---

## Phase 5: Knowledge Graph Construction

**Technique:** Graph data structure (NetworkX for prototyping, optionally Neo4j for a production-style graph DB), built from Phase 3b's extracted relations.

**Why a graph instead of just a relational table:** Drug interactions are naturally a network — Drug A relates to Drug B, which relates to Drug C. Graph traversal is a much more natural and efficient fit for "connected relationship" questions, and graph algorithms (shortest path, centrality) become available for free.

**Why NetworkX first, not straight to Neo4j:** NetworkX is a Python library — fast to prototype with, good for analysis and visualization. Neo4j is a full graph database — better for production querying at scale, but adds infrastructure overhead. Starting with NetworkX lets you validate the graph *logic* cheaply.

---

## Phase 6: Evaluation

**Technique:** Separate evaluation of retrieval (Precision@k, Recall@k) and generation (faithfulness scoring against a hand-labeled test set), plus a head-to-head embedding model benchmark.

**Why evaluate retrieval and generation separately:** These are two different failure modes. If retrieval fails (the right chunk was never found), the LLM cannot possibly generate a correct answer. If retrieval succeeds but generation fails (LLM ignores or misreads the retrieved chunk), that's a prompting/model problem. Diagnosing *which* stage is failing tells you what to actually fix.

**Why Precision@k and Recall@k specifically:** Precision@k tells you "of the top-k chunks retrieved, how many were actually relevant" (are you retrieving noise?). Recall@k tells you "of all the relevant chunks that exist, how many did you find in the top-k" (are you missing important information?).

**Why benchmark a biomedical model vs. a general embedding model:** This is the difference between a claim and evidence. Running the same retrieval eval with both embedding models turns an assumption into a defensible statement. The default biomedical benchmark model uses `safetensors`, avoiding unsafe legacy checkpoint loading.

---

## Phase 7: Backend, API & RAG

**Technique:** FastAPI, exposing separate endpoints (`/explain`, `/compare`, `/interactions`) plus the RAG generation layer with prompt guardrails.

**Why FastAPI over Flask:** FastAPI has built-in request/response validation (via Pydantic) and automatic interactive API docs — useful both for catching bugs early and for demonstrating you know modern Python API conventions.

**Why separate endpoints per feature instead of one generic `/ask` endpoint:** Each feature needs different logic (comparison needs two drug names and returns a table; interaction lookup needs a graph query, not vector search). Separating endpoints keeps each one simple, testable, and independently documented.

---

## Phase 8: Deployment

**Technique:** Docker Compose (bundling API, vector DB, and frontend as separate containers) deployed to a cloud host (Render/Fly.io/AWS).

**Why containerize at all:** Without containers, "it works on my machine" is a real risk — different Python/library versions between your dev environment and wherever it's deployed can silently break things. Docker packages the exact environment your code needs, so it runs identically anywhere.

**Why separate containers per service (not one giant container):** This mirrors how real production systems are built — each service (API, database, frontend) can be updated, scaled, or restarted independently.

---

## Phase 9: Stretch Goals

These are explicitly out of MVP scope but add interview depth if time allows:

| Stretch item | Technique | Why defer |
|---|---|---|
| **Similarity Explorer** | Unsupervised clustering over drug embeddings | Requires stable embedding pipeline + graph first |
| **React frontend** | React SPA replacing Streamlit | Streamlit is sufficient for MVP demo |
| **Neo4j migration** | Production graph DB replacing NetworkX | NetworkX validates logic; Neo4j adds infra overhead |
| **Text classification** | Fine-tuned DistilBERT section classifier | OpenFDA section fields make this low ROI early |

---

## How to Use This Document

For each phase, spend a day or two just reading/researching the concept (using the "why" explanations above as a starting point, not the full answer — go deeper on your own). Once you feel like you can explain the technique and its tradeoff in your own words, use a teaching-prompt to have an AI agent walk you through implementing that specific phase, sub-step by sub-step.
