#!/usr/bin/env python3
"""Show the record count and storage use of the AWS pgvector demo table."""

from __future__ import annotations

from index_aws_pgvector import get_connection


def main() -> None:
    with get_connection() as connection, connection.cursor() as cursor:
        chunk_count = cursor.execute(
            "SELECT count(*) FROM us_label_chunks"
        ).fetchone()[0]
        table_size = cursor.execute(
            "SELECT pg_size_pretty(pg_total_relation_size('us_label_chunks'))"
        ).fetchone()[0]

    print(f"Stored chunks: {chunk_count:,}")
    print(f"Table and index size: {table_size}")


if __name__ == "__main__":
    main()
