#!/usr/bin/env python3
"""
Clean and chunk US FDA drug label records for downstream NLP and RAG.

Usage:
    python scripts/preprocess_labels.py

Reads from:  data/raw/us/openfda_labels.jsonl  (Phase 1 output)
Writes to:   data/processed/us/cleaned_labels.jsonl
             data/processed/us/chunks.jsonl
             data/processed/us/cleaning_log.json
"""

import logging

from medcompare.cleaning.pipeline import LabelCleaningPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    print("=" * 64)
    print("MedCompare — Label Cleaning & Text Chunking (US)")
    print("=" * 64)

    pipeline = LabelCleaningPipeline(chunk_size=500, chunk_overlap=50)

    logger.info("Processing raw OpenFDA labels …")
    stats = pipeline.run()

    print()
    print("-" * 64)
    print(f"Raw records read       : {stats.raw_records_read:,}")
    print(f"Cleaned labels written : {stats.cleaned_records_written:,}")
    print(f"Text chunks created    : {stats.chunks_created:,}")
    print(f"Output dir             : data/processed/us/")
    print("-" * 64)


if __name__ == "__main__":
    main()
