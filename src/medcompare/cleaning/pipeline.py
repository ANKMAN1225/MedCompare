from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medcompare.cleaning.chunker import RecursiveCharacterChunker
from medcompare.cleaning.text_cleaner import clean_label_record
from medcompare.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class CleaningStats:
    raw_records_read: int = 0
    cleaned_records_written: int = 0
    chunks_created: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_records_read": self.raw_records_read,
            "cleaned_records_written": self.cleaned_records_written,
            "chunks_created": self.chunks_created,
        }


class LabelCleaningPipeline:
    """Cleans raw OpenFDA label records and produces semantically chunked output."""

    def __init__(
        self,
        settings: Settings | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        self.settings = settings or get_settings()
        self.chunker = RecursiveCharacterChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def run(
        self,
        input_path: Path | None = None,
        output_dir: Path | None = None,
    ) -> CleaningStats:
        input_path = input_path or (self.settings.data_dir / "raw" / "us" / "openfda_labels.jsonl")
        output_dir = output_dir or (self.settings.data_dir / "processed" / "us")
        output_dir.mkdir(parents=True, exist_ok=True)

        cleaned_output_path = output_dir / "cleaned_labels.jsonl"
        chunks_output_path = output_dir / "chunks.jsonl"
        log_path = output_dir / "cleaning_log.json"

        if not input_path.exists():
            raise FileNotFoundError(f"Raw data file not found at {input_path}. Please run Phase 1 ingestion first.")

        stats = CleaningStats()

        with (
            open(input_path, "r", encoding="utf-8") as infile,
            open(cleaned_output_path, "w", encoding="utf-8") as cleaned_out,
            open(chunks_output_path, "w", encoding="utf-8") as chunks_out,
        ):
            for line in infile:
                line = line.strip()
                if not line:
                    continue

                stats.raw_records_read += 1
                raw_record = json.loads(line)

                # Step 1: Clean raw record
                cleaned_record = clean_label_record(raw_record)
                cleaned_out.write(json.dumps(cleaned_record, ensure_ascii=False) + "\n")
                stats.cleaned_records_written += 1

                # Step 2: Recursive chunking with section metadata
                chunks = self.chunker.chunk_cleaned_record(cleaned_record)
                for chunk in chunks:
                    chunks_out.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
                    stats.chunks_created += 1

        # Write cleaning log
        with open(log_path, "w", encoding="utf-8") as log_file:
            json.dump(stats.to_dict(), log_file, indent=2)

        return stats
