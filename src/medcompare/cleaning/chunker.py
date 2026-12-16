from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    region: str
    brand_name: str | None
    generic_name: str | None
    section: str
    text: str
    chunk_index: int
    char_length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "region": self.region,
            "brand_name": self.brand_name,
            "generic_name": self.generic_name,
            "section": self.section,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "char_length": self.char_length,
        }


class RecursiveCharacterChunker:
    """Recursively splits text into chunks targeting specified chunk_size on natural boundaries."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", "; ", ", ", " "]

    def split_text(self, text: str, separators: list[str] | None = None) -> list[str]:
        """Recursively split a text string into chunks respecting chunk_size and chunk_overlap."""
        if not text:
            return []

        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text]

        available_separators = separators if separators is not None else self.separators

        def _split_into_leaves(t: str, seps: list[str]) -> list[str]:
            t = t.strip()
            if not t:
                return []
            if len(t) <= self.chunk_size:
                return [t]
            chosen = ""
            new_seps: list[str] = []
            for i, sep in enumerate(seps):
                if sep in t:
                    chosen = sep
                    new_seps = seps[i + 1 :]
                    break

            if not chosen:
                return [t[i : i + self.chunk_size] for i in range(0, len(t), self.chunk_size)]

            splits = t.split(chosen)
            leaves: list[str] = []
            for s in splits:
                s = s.strip()
                if not s:
                    continue
                if len(s) > self.chunk_size and new_seps:
                    leaves.extend(_split_into_leaves(s, new_seps))
                else:
                    leaves.append(s)
            return leaves

        leaves = _split_into_leaves(text, available_separators)

        chunks: list[str] = []
        current_chunk: list[str] = []
        current_length = 0

        for leaf in leaves:
            sep_len = 1 if current_chunk else 0
            if current_length + len(leaf) + sep_len > self.chunk_size and current_chunk:
                joined_text = " ".join(current_chunk).strip()
                if joined_text:
                    chunks.append(joined_text)

                # Keep overlap
                if self.chunk_overlap > 0:
                    overlap_splits: list[str] = []
                    overlap_len = 0
                    for prev_s in reversed(current_chunk):
                        add_len = len(prev_s) + (1 if overlap_splits else 0)
                        if overlap_len + add_len > self.chunk_overlap and overlap_splits:
                            break
                        if overlap_len + add_len + len(leaf) + (1 if overlap_splits else 0) > self.chunk_size:
                            break
                        overlap_splits.insert(0, prev_s)
                        overlap_len += add_len
                    current_chunk = overlap_splits
                    current_length = overlap_len
                else:
                    current_chunk = []
                    current_length = 0

            current_chunk.append(leaf)
            current_length += len(leaf) + (1 if len(current_chunk) > 1 else 0)

        if current_chunk:
            final_text = " ".join(current_chunk).strip()
            if final_text:
                chunks.append(final_text)

        return chunks

    def chunk_cleaned_record(self, cleaned_record: dict[str, Any]) -> list[TextChunk]:
        """Convert a cleaned label record's sections into tagged TextChunks."""
        doc_id = cleaned_record.get("id") or cleaned_record.get("set_id") or "unknown"
        region = cleaned_record.get("region", "US")
        brand_name = cleaned_record.get("brand_name")
        generic_name = cleaned_record.get("generic_name")
        sections = cleaned_record.get("sections", {})

        all_chunks: list[TextChunk] = []
        chunk_counter = 0

        for section_name, section_text in sections.items():
            text_chunks = self.split_text(section_text)
            for idx, text_segment in enumerate(text_chunks):
                chunk_id = f"{doc_id}_{section_name}_{chunk_counter}"
                all_chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        region=region,
                        brand_name=brand_name,
                        generic_name=generic_name,
                        section=section_name,
                        text=text_segment,
                        chunk_index=chunk_counter,
                        char_length=len(text_segment),
                    )
                )
                chunk_counter += 1

        return all_chunks
