from __future__ import annotations

import copy
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from medcompare.vector_store.store import LocalVectorStore
from medcompare.embeddings.generator import EmbeddingGenerator
from medcompare.graph.query import GraphQueryEngine
from .llm_client import LLMClient
from .prompts import (
    COMPARE_PROMPT,
    EXPLAIN_PROMPT,
    INTERACTION_PROMPT,
    SECTION_EXPLAIN_PROMPT,
)

logger = logging.getLogger(__name__)

FULL_EXPLAIN_SECTIONS = (
    "indications_and_usage",
    "dosage_and_administration",
    "adverse_reactions",
    "warnings_and_cautions",
    "warnings",
    "contraindications",
    "drug_interactions",
)

MED_SAFETY_NOTE = (
    "Always talk to your doctor or pharmacist before making decisions about your medication."
)
INTERACTION_SAFETY_NOTE = (
    "If you are taking multiple medicines, always let your doctor or pharmacist know "
    "so they can check for interactions."
)

_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions|"
    r"<\s*/?\s*script|system\s*:|assistant\s*:|you\s+are\s+now\s+)",
    re.IGNORECASE,
)


class _TTLCache:
    """Thread-safe bounded LRU+TTL cache for RAG responses."""

    def __init__(self, max_size: int = 256, ttl_seconds: float = 3600.0) -> None:
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[Any, ...], tuple[float, Dict[str, Any]]] = OrderedDict()

    def get(self, key: tuple[Any, ...]) -> Optional[Dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return copy.deepcopy(value)

    def set(self, key: tuple[Any, ...], value: Dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            self._store[key] = (now + self._ttl, copy.deepcopy(value))
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class RAGEngine:
    """Core RAG engine orchestrating retrieval, guardrails, and generation."""

    def __init__(
        self,
        vector_store: LocalVectorStore,
        embedding_generator: EmbeddingGenerator,
        graph_engine: GraphQueryEngine,
        llm_client: LLMClient,
        cache_ttl_seconds: float = 3600.0,
    ):
        self.vector_store = vector_store
        self.embed_gen = embedding_generator
        self.graph_engine = graph_engine
        self.llm = llm_client
        self._cache = _TTLCache(max_size=256, ttl_seconds=cache_ttl_seconds)

    def clear_cache(self) -> None:
        """Clear cached RAG responses."""
        self._cache.clear()

    @staticmethod
    def _sanitize_drug_input(value: str, field_name: str = "drug_name") -> str:
        """Validate and sanitize user-supplied drug or section strings."""
        cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", value or "").strip()
        if not cleaned:
            raise ValueError(f"'{field_name}' must not be empty.")
        if len(cleaned) > 120:
            raise ValueError(f"'{field_name}' exceeds maximum length of 120 characters.")
        if _INJECTION_PATTERNS.search(cleaned):
            raise ValueError(f"'{field_name}' contains disallowed instruction-like text.")
        return cleaned

    @staticmethod
    def _postprocess_answer(answer: str, safety_note: str) -> str:
        """Enforce output guardrails: strip leaked chunk IDs and ensure safety note."""
        cleaned = re.sub(r"\s*\[?chunk_id:\s*[^\]\s]+\]?", "", answer).strip()
        if safety_note.lower() not in cleaned.lower():
            cleaned = f"{cleaned}\n\n{safety_note}"
        return cleaned

    def _format_chunks(self, chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into a single text block for the prompt."""
        if not chunks:
            return "No relevant excerpts found."
        
        formatted = []
        for i, chunk in enumerate(chunks, 1):
            meta = chunk.get("metadata", {})
            section = meta.get("section", "unknown_section").upper()
            text = chunk.get("text", "")
            chunk_id = chunk.get("id", "unknown-chunk")
            formatted.append(f"--- Excerpt {i} | chunk_id: {chunk_id} | {section} ---\n{text}\n")
        return "\n".join(formatted)

    @staticmethod
    def _deduplicate_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Keep only the highest-ranked occurrence of identical label text."""
        seen_text: set[str] = set()
        unique_chunks: List[Dict[str, Any]] = []
        for chunk in chunks:
            normalized_text = re.sub(r"\s+", " ", chunk.get("text", "").strip()).casefold()
            if normalized_text and normalized_text not in seen_text:
                seen_text.add(normalized_text)
                unique_chunks.append(chunk)
        return unique_chunks

    def explain(
        self,
        drug_name: str,
        top_k: int = 3,
        section: Optional[str] = None,
        generic_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve info for a single drug and generate an explanation."""
        drug_name = self._sanitize_drug_input(drug_name, "drug_name")
        norm_section = (
            self._sanitize_drug_input(section, "section")
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
            if section
            else None
        )
        cache_key = (
            "explain",
            drug_name.upper(),
            (generic_name or "").upper(),
            norm_section or "",
            top_k,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        query_text = f"What are the indications, usage, and warnings for {drug_name}?"
        if norm_section:
            query_text = f"What are the {norm_section.replace('_', ' ')} for {drug_name}?"
        q_emb = self.embed_gen.embed_text(query_text)

        names_to_try = [drug_name.upper()]
        if generic_name and generic_name.upper() not in names_to_try:
            names_to_try.append(generic_name.upper())

        def retrieve_section(section_name: str, section_query: str, count: int = 3) -> List[Dict[str, Any]]:
            section_embedding = self.embed_gen.embed_text(section_query)
            for name in names_to_try:
                for field in ["brand_name", "generic_name"]:
                    results = self.vector_store.search(
                        section_embedding,
                        top_k=count,
                        filter_metadata={field: name, "section": section_name},
                    )
                    if results:
                        return results
            return []

        if norm_section:
            chunks = retrieve_section(norm_section, query_text, count=max(top_k, 3))
        else:
            # Try the fast batched path if the store supports it (PgVectorStore).
            if hasattr(self.vector_store, "search_multi_section"):
                chunks = self.vector_store.search_multi_section(
                    query_embedding=q_emb,
                    drug_names=names_to_try,
                    sections=list(FULL_EXPLAIN_SECTIONS),
                    top_k_per_section=1,
                )
            else:
                # Fallback for LocalVectorStore: one query per section.
                chunks = []
                for section_name in FULL_EXPLAIN_SECTIONS:
                    chunks.extend(
                        retrieve_section(
                            section_name,
                            f"What are the {section_name.replace('_', ' ')} for {drug_name}?",
                        )
                    )

                # Fall back to any matching label passage for sparse OTC records.
                if not chunks:
                    for name in names_to_try:
                        for field in ["brand_name", "generic_name"]:
                            chunks = self.vector_store.search(
                                q_emb, top_k=top_k, filter_metadata={field: name}
                            )
                            if chunks:
                                break
                        if chunks:
                            break

        # Many OpenFDA product labels contain identical wording. For a single
        # explanation, one strongest unique passage is clearer than duplicates.
        chunks = self._deduplicate_chunks(chunks)
        if norm_section:
            chunks = chunks[:top_k]

        # Zero-evidence guardrail: never invoke the LLM when no FDA passages were retrieved.
        if not chunks:
            section_note = f" for section '{norm_section}'" if norm_section else ""
            result = {
                "answer": (
                    f"No verified FDA label excerpts were found for {drug_name}{section_note}. "
                    f"We cannot provide an explanation without verified FDA evidence.\n\n"
                    f"{MED_SAFETY_NOTE}"
                ),
                "sources": [],
            }
            self._cache.set(cache_key, result)
            return result

        context = self._format_chunks(chunks)
        if norm_section:
            section_title = norm_section.replace("_", " ").title()
            prompt = SECTION_EXPLAIN_PROMPT.format(
                context=context,
                drug_name=drug_name,
                section_title=section_title,
            )
        else:
            prompt = EXPLAIN_PROMPT.format(context=context, drug_name=drug_name)

        answer = self._postprocess_answer(self.llm.generate(prompt), MED_SAFETY_NOTE)

        sources = [
            {
                "chunk_id": c.get("id", ""),
                "section": c.get("metadata", {}).get("section", ""),
                "text": c.get("text", ""),
                "score": c.get("score", 0.0),
            }
            for c in chunks
        ]

        result = {
            "answer": answer,
            "sources": sources,
        }
        self._cache.set(cache_key, result)
        return result

    def compare(
        self,
        drug_a: str,
        drug_b: str,
        generic_a: Optional[str] = None,
        generic_b: Optional[str] = None,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """Retrieve info for two drugs and generate a comparison.
        
        Tries brand name, then generic name, then INN for each drug so that
        a product like 'Ibuprofen Dye Free' still retrieves ibuprofen chunks.
        """
        drug_a = self._sanitize_drug_input(drug_a, "drug_a")
        drug_b = self._sanitize_drug_input(drug_b, "drug_b")
        cache_key = (
            "compare",
            drug_a.upper(),
            drug_b.upper(),
            (generic_a or "").upper(),
            (generic_b or "").upper(),
            top_k,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        def _retrieve(drug_name: str, generic_name: Optional[str]) -> List[Dict[str, Any]]:
            q_emb = self.embed_gen.embed_text(
                f"indications uses warnings side effects dosage for {drug_name}"
            )
            # Build name candidates: resolved brand → user input → generic/INN
            candidates = [drug_name.upper()]
            if generic_name and generic_name.upper() not in candidates:
                candidates.append(generic_name.upper())
            # Also try just the first word of brand (strips "Dye Free", "200 mg" etc.)
            first_word = drug_name.split()[0].upper()
            if first_word not in candidates:
                candidates.append(first_word)

            chunks: List[Dict[str, Any]] = []
            for name in candidates:
                for field in ["brand_name", "generic_name"]:
                    results = self.vector_store.search(
                        q_emb, top_k=top_k, filter_metadata={field: name}
                    )
                    if results:
                        chunks = results
                        break
                if chunks:
                    break

            # Deduplicate by chunk id so the LLM doesn't see repeated passages
            seen: set = set()
            deduped: List[Dict[str, Any]] = []
            for c in chunks:
                cid = c.get("id", "")
                if cid not in seen:
                    seen.add(cid)
                    deduped.append(c)
            return deduped

        chunks_a = _retrieve(drug_a, generic_a)
        chunks_b = _retrieve(drug_b, generic_b)

        # Zero-evidence guardrail: if neither drug has any retrieved evidence, avoid calling LLM.
        if not chunks_a and not chunks_b:
            result = {
                "answer": (
                    f"No verified FDA label excerpts were found for {drug_a} or {drug_b}. "
                    f"A comparison cannot be generated without verified FDA evidence.\n\n"
                    f"{MED_SAFETY_NOTE}"
                ),
                "sources_a": [],
                "sources_b": [],
            }
            self._cache.set(cache_key, result)
            return result

        context_a = self._format_chunks(chunks_a)
        context_b = self._format_chunks(chunks_b)

        prompt = COMPARE_PROMPT.format(
            drug_a=drug_a,
            drug_b=drug_b,
            context_a=context_a,
            context_b=context_b,
        )

        answer = self._postprocess_answer(self.llm.generate(prompt), MED_SAFETY_NOTE)

        sources_a = [
            {
                "chunk_id": c.get("id"),
                "section": c.get("metadata", {}).get("section"),
                "text": c.get("text"),
            }
            for c in chunks_a
        ]
        sources_b = [
            {
                "chunk_id": c.get("id"),
                "section": c.get("metadata", {}).get("section"),
                "text": c.get("text"),
            }
            for c in chunks_b
        ]

        result = {
            "answer": answer,
            "sources_a": sources_a,
            "sources_b": sources_b,
        }
        self._cache.set(cache_key, result)
        return result

    def get_interactions(self, drug_a: str, drug_b: Optional[str] = None) -> Dict[str, Any]:
        """Query knowledge graph for interactions and summarize via LLM."""
        drug_a = self._sanitize_drug_input(drug_a, "drug_a").lower()
        drug_b_clean = self._sanitize_drug_input(drug_b, "drug_b").lower() if drug_b else None

        cache_key = ("interactions", drug_a, drug_b_clean or "")
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        if drug_b_clean:
            interactions = self.graph_engine.check_interaction(drug_a, drug_b_clean)
            graph_path = self.graph_engine.find_shortest_path(drug_a, drug_b_clean)
        else:
            interactions = self.graph_engine.get_interactions(drug_a)
            graph_path = None

        # Zero-evidence guardrail: return deterministic message if graph has no interactions.
        if not interactions:
            result = {
                "answer": (
                    "## Drug Interaction Summary\n"
                    "No matching interaction was found in this project's knowledge graph. "
                    "This does not confirm that no interaction exists.\n\n"
                    f"{INTERACTION_SAFETY_NOTE}"
                ),
                "interactions": [],
                "graph_path": graph_path,
            }
            self._cache.set(cache_key, result)
            return result

        # Format interactions concisely to fit in prompt
        formatted_interactions = json.dumps(interactions, indent=2)[:5000]
        prompt = INTERACTION_PROMPT.format(interactions=formatted_interactions)
        answer = self._postprocess_answer(self.llm.generate(prompt), INTERACTION_SAFETY_NOTE)

        result = {
            "answer": answer,
            "interactions": interactions,
            "graph_path": graph_path,
        }
        self._cache.set(cache_key, result)
        return result
