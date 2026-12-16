#!/usr/bin/env python3
"""
Ingest US FDA drug labels from the OpenFDA API.

Usage:
    python scripts/ingest_openfda.py

Reads configuration from .env (see .env.example).
Output:  data/raw/us/openfda_labels.jsonl
         data/raw/us/ingestion_log.json
"""

import logging

from medcompare.ingestion.openfda import OpenFDAIngestor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    print("=" * 64)
    print("MedCompare — US OpenFDA Drug Label Ingestion")
    print("=" * 64)

    ingestor = OpenFDAIngestor()

    # Fetch every record in the OpenFDA drug-label endpoint.  Pagination follows
    # the API's next-link until the full corpus has been written.
    max_records = None
    logger.info("Fetching the complete OpenFDA drug-label corpus …")

    result = ingestor.ingest(limit=100, max_records=max_records)

    print()
    print("-" * 64)
    print(f"Records ingested : {result.stats.records_written:,}")
    print(f"Pages fetched    : {result.stats.pages_fetched:,}")
    print(f"Output           : {result.output_path}")
    print(f"Log              : {result.log_path}")
    if result.stats.errors:
        print(f"Errors           : {len(result.stats.errors)}")
    print("-" * 64)


if __name__ == "__main__":
    main()
