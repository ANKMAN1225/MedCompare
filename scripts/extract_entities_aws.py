#!/usr/bin/env python3
"""Run Phase 3 by streaming OpenFDA chunks from AWS RDS into AWS RDS.

The script reads small batches from ``us_label_chunks`` and upserts its NLP
results into ``us_label_relations``. It never exports the chunk corpus locally.
"""

from __future__ import annotations

import argparse
import json
import logging

from index_aws_pgvector import TABLE_NAME, get_connection
from medcompare.nlp.pipeline import NLPExtractionPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RELATIONS_TABLE = "us_label_relations"


def initialize_schema(connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {RELATIONS_TABLE} (
                chunk_id TEXT PRIMARY KEY REFERENCES {TABLE_NAME}(chunk_id) ON DELETE CASCADE,
                source_drug TEXT NOT NULL,
                section TEXT NOT NULL,
                entities JSONB NOT NULL,
                interactions JSONB NOT NULL,
                processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
    connection.commit()


def save_batch(connection, records: list[dict]) -> None:
    if not records:
        return
    rows = [
        (
            record["chunk_id"],
            record["source_drug"],
            record["section"],
            json.dumps(record["entities"]),
            json.dumps(record["interactions"]),
        )
        for record in records
    ]
    with connection.cursor() as cursor:
        cursor.executemany(
            f"""
            INSERT INTO {RELATIONS_TABLE}
                (chunk_id, source_drug, section, entities, interactions)
            VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
            ON CONFLICT (chunk_id) DO UPDATE SET
                source_drug = EXCLUDED.source_drug,
                section = EXCLUDED.section,
                entities = EXCLUDED.entities,
                interactions = EXCLUDED.interactions,
                processed_at = NOW()
            """,
            rows,
        )
    connection.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="en_core_sci_sm")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="Use only for a smoke test.")
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Re-run chunks already present in us_label_relations.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    logger.info("Loading biomedical NLP model: %s", args.model)
    pipeline = NLPExtractionPipeline(model_name=args.model)
    stats = {
        "chunks_processed": 0,
        "entities_extracted": 0,
        "interactions_extracted": 0,
        "skipped_chunks": 0,
    }

    with get_connection() as reader_connection, get_connection() as writer_connection:
        initialize_schema(writer_connection)
        # A named cursor streams from PostgreSQL instead of copying all rows into RAM.
        with reader_connection.cursor(name="label_chunk_stream") as reader:
            where_clause = "" if args.reprocess else f"WHERE relations.chunk_id IS NULL"
            reader.execute(
                f"""
                SELECT chunks.chunk_id, chunks.brand_name, chunks.generic_name,
                       chunks.section, chunks.content
                FROM {TABLE_NAME} AS chunks
                LEFT JOIN {RELATIONS_TABLE} AS relations
                    ON relations.chunk_id = chunks.chunk_id
                {where_clause}
                ORDER BY chunks.doc_id, chunks.chunk_id
                """
            )
            while True:
                if args.limit is not None and stats["chunks_processed"] >= args.limit:
                    break
                rows = reader.fetchmany(args.batch_size)
                if not rows:
                    break
                results: list[dict] = []
                for chunk_id, brand_name, generic_name, section, content in rows:
                    if args.limit is not None and stats["chunks_processed"] >= args.limit:
                        break
                    result = pipeline.process_chunk(
                        {
                            "chunk_id": chunk_id,
                            "brand_name": brand_name,
                            "generic_name": generic_name,
                            "section": section,
                            "text": content,
                        },
                        stats,
                    )
                    if result is not None:
                        results.append(result)
                save_batch(writer_connection, results)
                logger.info(
                    "Processed %s chunks (%s interactions)",
                    stats["chunks_processed"],
                    stats["interactions_extracted"],
                )

    logger.info("Phase 3 complete. Stats: %s", stats)


if __name__ == "__main__":
    main()
