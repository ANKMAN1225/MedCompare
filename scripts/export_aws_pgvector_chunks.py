#!/usr/bin/env python3
"""Export every currently stored AWS pgvector chunk for NLP graph processing.

The export is read-only: it does not alter the RDS table.  It lets Phase 3
and Phase 5 use exactly the same data that the application searches in AWS.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medcompare.config import get_settings
from index_aws_pgvector import TABLE_NAME, get_connection


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.data_dir / "processed" / "us" / "aws_current" / "chunks.jsonl",
        help="Local JSONL file to create from the current RDS rows.",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    exported = 0
    documents: set[str] = set()
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            f"""
            SELECT chunk_id, doc_id, brand_name, generic_name, section, content
            FROM {TABLE_NAME}
            ORDER BY doc_id, chunk_id
            """
        )
        with args.output.open("w", encoding="utf-8") as output_file:
            for chunk_id, doc_id, brand_name, generic_name, section, content in cursor:
                output_file.write(
                    json.dumps(
                        {
                            "chunk_id": chunk_id,
                            "doc_id": doc_id,
                            "brand_name": brand_name,
                            "generic_name": generic_name,
                            "section": section,
                            "text": content,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                exported += 1
                documents.add(doc_id)

    print(f"Documents exported: {len(documents):,}")
    print(f"Chunks exported:    {exported:,}")
    print(f"Output:             {args.output}")


if __name__ == "__main__":
    main()
