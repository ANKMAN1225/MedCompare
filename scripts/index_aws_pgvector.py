#!/usr/bin/env python3
"""Stream a small OpenFDA RAG demo subset into AWS RDS PostgreSQL + pgvector.

The script never builds a local vector index.  It embeds a bounded number of
label documents and immediately upserts each batch into RDS.

Required .env values:
    PGVECTOR_HOST, PGVECTOR_DATABASE, PGVECTOR_USER, PGVECTOR_PASSWORD

Example:
    python scripts/index_aws_pgvector.py --max-documents 1000
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg

from medcompare.config import get_settings
from medcompare.embeddings.generator import EmbeddingGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

TABLE_NAME = "us_label_chunks"
EMBEDDING_DIMENSION = 384


def get_connection() -> psycopg.Connection:
    """Create a TLS-protected connection with aggressive TCP keepalives."""
    required = ["PGVECTOR_HOST", "PGVECTOR_DATABASE", "PGVECTOR_USER", "PGVECTOR_PASSWORD"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing required .env values: {', '.join(missing)}")

    return psycopg.connect(
        host=os.environ["PGVECTOR_HOST"],
        port=int(os.getenv("PGVECTOR_PORT", "5432")),
        dbname=os.environ["PGVECTOR_DATABASE"],
        user=os.environ["PGVECTOR_USER"],
        password=os.environ["PGVECTOR_PASSWORD"],
        sslmode=os.getenv("PGVECTOR_SSLMODE", "require"),
        connect_timeout=int(os.getenv("PGVECTOR_CONNECT_TIMEOUT", "30")),
        keepalives=1,
        keepalives_idle=20,
        keepalives_interval=10,
        keepalives_count=5,
    )


def initialize_schema(connection: psycopg.Connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                brand_name TEXT,
                generic_name TEXT,
                section TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding vector({EMBEDDING_DIMENSION}) NOT NULL
            )
            """
        )
    connection.commit()


def get_existing_doc_ids(connection: psycopg.Connection) -> set[str]:
    """Fetch set of document IDs already indexed in AWS RDS to skip re-indexing."""
    with connection.cursor() as cursor:
        cursor.execute(f"SELECT DISTINCT doc_id FROM {TABLE_NAME};")
        return set(row[0] for row in cursor.fetchall())


def iter_document_chunks(
    input_path: Path, max_documents: int, skip_doc_ids: set[str] | None = None
) -> Iterator[dict[str, Any]]:
    """Yield chunks for new documents up to max_documents without loading full JSONL."""
    seen_doc_ids: set[str] = set()
    skip_set = skip_doc_ids or set()
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            chunk = json.loads(line)
            doc_id = str(chunk.get("doc_id") or "")
            if not doc_id:
                continue
            if doc_id in skip_set:
                continue
            if doc_id not in seen_doc_ids:
                if len(seen_doc_ids) >= max_documents:
                    break
                seen_doc_ids.add(doc_id)
            yield chunk


def vector_literal(values: list[float]) -> str:
    """Format an embedding in pgvector's text input syntax."""
    return "[" + ",".join(str(value) for value in values) + "]"


def get_database_size_bytes(connection: psycopg.Connection) -> int:
    """Return the total disk space consumed by the current database in bytes."""
    with connection.cursor() as cursor:
        cursor.execute("SELECT pg_database_size(current_database());")
        row = cursor.fetchone()
        return int(row[0]) if row else 0


def format_bytes(num_bytes: int) -> str:
    """Format bytes into readable string (MB/GB)."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:3.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"


def upsert_batch(
    connection: psycopg.Connection,
    chunks: list[dict[str, Any]],
    generator: EmbeddingGenerator,
) -> int:
    embeddings = generator.embed_batch([str(chunk["text"]) for chunk in chunks])
    rows = [
        (
            str(chunk["chunk_id"]),
            str(chunk["doc_id"]),
            chunk.get("brand_name"),
            chunk.get("generic_name"),
            str(chunk["section"]),
            str(chunk["text"]),
            vector_literal(embedding),
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]
    with connection.cursor() as cursor:
        cursor.executemany(
            f"""
            INSERT INTO {TABLE_NAME}
                (chunk_id, doc_id, brand_name, generic_name, section, content, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (chunk_id) DO UPDATE SET
                doc_id = EXCLUDED.doc_id,
                brand_name = EXCLUDED.brand_name,
                generic_name = EXCLUDED.generic_name,
                section = EXCLUDED.section,
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding
            """,
            rows,
        )
    connection.commit()
    return len(rows)


def drop_search_index(connection: psycopg.Connection) -> None:
    """Drop the HNSW index temporarily during bulk loading to enable fast streaming."""
    with connection.cursor() as cursor:
        logger.info("Dropping HNSW index on %s for high-speed bulk ingestion...", TABLE_NAME)
        cursor.execute(f"DROP INDEX IF EXISTS {TABLE_NAME}_embedding_hnsw;")
    connection.commit()


def create_search_index(connection: psycopg.Connection, index_type: str = "ivfflat") -> None:
    """Rebuild vector index once after bulk streaming completes.

    Default is 'ivfflat' which builds orders of magnitude faster and consumes
    far less RAM/IO than 'hnsw' on large multi-million vector tables.
    Use 'none' to skip index building entirely.
    """
    if index_type == "none":
        logger.info("Skipping vector index creation as requested.")
        return

    logger.info("Building %s vector index (cosine) on %s...", index_type.upper(), TABLE_NAME)
    connection.commit()
    connection.autocommit = True
    try:
        with connection.cursor() as cursor:
            cursor.execute("SET maintenance_work_mem = '128MB';")
            if index_type == "ivfflat":
                # lists = 2000 is suitable for ~1M - 5M rows
                cursor.execute(
                    f"""
                    CREATE INDEX CONCURRENTLY IF NOT EXISTS {TABLE_NAME}_embedding_ivfflat
                    ON {TABLE_NAME}
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 2000);
                    """
                )
                logger.info("IVFFlat vector index built successfully.")
            else:
                cursor.execute(
                    f"""
                    CREATE INDEX CONCURRENTLY IF NOT EXISTS {TABLE_NAME}_embedding_hnsw
                    ON {TABLE_NAME}
                    USING hnsw (embedding vector_cosine_ops);
                    """
                )
                logger.info("HNSW vector index built successfully.")
    except Exception as exc:
        logger.warning("Index build failed (%s). Continuing without vector index.", exc)
    finally:
        connection.autocommit = False


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=settings.data_dir / "processed" / "us" / "chunks.jsonl",
    )
    parser.add_argument("--max-documents", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--allocated-storage-gb",
        type=float,
        default=20.0,
        help="Allocated AWS RDS storage size in GB (Free tier default is 20 GB).",
    )
    parser.add_argument(
        "--buffer-gb",
        type=float,
        default=2.0,
        help="Safety buffer in GB. Ingestion halts if free disk headroom drops below this buffer.",
    )
    parser.add_argument(
        "--max-db-size-gb",
        type=float,
        default=None,
        help="Absolute maximum database size in GB before halting (e.g. 18.0). Overrides buffer-gb calculation if specified.",
    )
    parser.add_argument(
        "--index-type",
        choices=["ivfflat", "hnsw", "none"],
        default="ivfflat",
        help="Type of vector index to create (default: ivfflat; 'none' skips creation).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip documents already present in RDS (enabled by default).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Disable resume mode; re-evaluate and upsert all documents from start.",
    )
    args = parser.parse_args()

    if args.max_documents < 1 or args.batch_size < 1:
        parser.error("--max-documents and --batch-size must be positive")
    if not args.input.exists():
        parser.error(f"Input file not found: {args.input}")

    # Calculate hard stop limit in bytes
    if args.max_db_size_gb is not None:
        max_allowed_db_bytes = int(args.max_db_size_gb * (1024 ** 3))
    else:
        allowed_gb = max(0.5, args.allocated_storage_gb - args.buffer_gb)
        max_allowed_db_bytes = int(allowed_gb * (1024 ** 3))

    logger.info(
        "Storage Safety Guard active: max DB size threshold set to %s (Allocated: %.1f GB, Buffer: %.1f GB)",
        format_bytes(max_allowed_db_bytes),
        args.allocated_storage_gb,
        args.buffer_gb,
    )

    generator = EmbeddingGenerator(model_name=settings.embedding_model_name)
    if generator.is_fallback:
        raise RuntimeError("Embedding model failed to load; refusing mock embeddings.")
    if generator.embedding_dim != EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"Expected {EMBEDDING_DIMENSION}-dimension embeddings, got "
            f"{generator.embedding_dim}."
        )

    total_chunks = 0
    batch: list[dict[str, Any]] = []
    with get_connection() as connection:
        initialize_schema(connection)
        
        current_db_bytes = get_database_size_bytes(connection)
        logger.info("Initial RDS database size: %s", format_bytes(current_db_bytes))
        if current_db_bytes >= max_allowed_db_bytes:
            logger.error(
                "Database size %s has already reached or exceeded the safe threshold %s! Halting immediately.",
                format_bytes(current_db_bytes),
                format_bytes(max_allowed_db_bytes),
            )
            return

        existing_doc_ids: set[str] = set()
        if args.resume:
            logger.info("Checking RDS for existing documents to resume cleanly...")
            existing_doc_ids = get_existing_doc_ids(connection)
            logger.info("Found %s existing documents in RDS. Skipping their chunks.", len(existing_doc_ids))

        # Drop the HNSW index before starting bulk stream
        drop_search_index(connection)

        storage_check_counter = 0

        for chunk in iter_document_chunks(args.input, args.max_documents, skip_doc_ids=existing_doc_ids):
            batch.append(chunk)
            if len(batch) >= args.batch_size:
                total_chunks += upsert_batch(connection, batch, generator)
                batch.clear()
                storage_check_counter += 1

                # Periodically verify database size (every 5 batches / 320 chunks)
                if storage_check_counter % 5 == 0:
                    current_db_bytes = get_database_size_bytes(connection)
                    logger.info(
                        "Uploaded %s chunks | Current RDS DB size: %s / %s max allowed",
                        total_chunks,
                        format_bytes(current_db_bytes),
                        format_bytes(max_allowed_db_bytes),
                    )
                    if current_db_bytes >= max_allowed_db_bytes:
                        logger.warning(
                            "Safety limit reached! Current DB size (%s) reached allowed ceiling (%s). "
                            "Stopping upload to protect AWS disk buffer.",
                            format_bytes(current_db_bytes),
                            format_bytes(max_allowed_db_bytes),
                        )
                        break
                else:
                    logger.info("Uploaded %s chunks", total_chunks)

        if batch and current_db_bytes < max_allowed_db_bytes:
            total_chunks += upsert_batch(connection, batch, generator)
            current_db_bytes = get_database_size_bytes(connection)
            logger.info(
                "Uploaded %s chunks | Current RDS DB size: %s",
                total_chunks,
                format_bytes(current_db_bytes),
            )

        logger.info("Ensuring search index is built/updated...")
        create_search_index(connection, index_type=args.index_type)

    logger.info("Finished uploading %s chunks to AWS RDS.", total_chunks)


if __name__ == "__main__":
    main()
