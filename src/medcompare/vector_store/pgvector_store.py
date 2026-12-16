from __future__ import annotations

import logging
import os
import queue
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg

logger = logging.getLogger(__name__)


class PgVectorStore:
    """Thread-safe RDS PostgreSQL/pgvector retrieval store for MedCompare."""

    _FILTER_COLUMNS = {"brand_name", "generic_name", "section"}

    def __init__(self, max_pool_size: int = 5) -> None:
        self._conninfo = {
            "host": os.environ["PGVECTOR_HOST"],
            "port": int(os.getenv("PGVECTOR_PORT", "5432")),
            "dbname": os.environ["PGVECTOR_DATABASE"],
            "user": os.environ["PGVECTOR_USER"],
            "password": os.environ["PGVECTOR_PASSWORD"],
            "sslmode": os.getenv("PGVECTOR_SSLMODE", "require"),
            "connect_timeout": int(os.getenv("PGVECTOR_CONNECT_TIMEOUT", "10")),
        }
        self._max_pool_size = max(1, max_pool_size)
        self._pool: queue.LifoQueue[psycopg.Connection] = queue.LifoQueue(
            maxsize=self._max_pool_size
        )
        # Validate initial connectivity on startup
        self._release_connection(self._acquire_connection())

    def _new_connection(self) -> psycopg.Connection:
        return psycopg.connect(**self._conninfo, autocommit=True)

    def _acquire_connection(self) -> psycopg.Connection:
        try:
            conn = self._pool.get_nowait()
            if not conn.closed:
                return conn
        except queue.Empty:
            pass
        return self._new_connection()

    def _release_connection(self, conn: psycopg.Connection | None) -> None:
        if conn is None or conn.closed:
            return
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            conn.close()

    def _run_query(self, fn):
        """Execute a DB operation using a pooled connection, retrying once on OperationalError."""
        conn = self._acquire_connection()
        try:
            result = fn(conn)
            self._release_connection(conn)
            return result
        except psycopg.OperationalError:
            try:
                conn.close()
            except Exception:
                pass
            fresh_conn = self._new_connection()
            try:
                result = fn(fresh_conn)
                self._release_connection(fresh_conn)
                return result
            except Exception:
                try:
                    fresh_conn.close()
                except Exception:
                    pass
                raise
        except Exception:
            self._release_connection(conn)
            raise

    def count(self) -> int:
        def _op(conn: psycopg.Connection) -> int:
            with conn.cursor() as cursor:
                return cursor.execute("SELECT count(*) FROM us_label_chunks").fetchone()[0]
        return self._run_query(_op)

    def get_catalog_pairs(self) -> list[dict[str, str]]:
        """Return distinct (brand_name, generic_name) pairs for DrugResolver startup."""
        def _op(conn: psycopg.Connection) -> list[tuple[str, str]]:
            with conn.cursor() as cursor:
                return cursor.execute(
                    """
                    SELECT DISTINCT
                        COALESCE(brand_name, ''),
                        COALESCE(generic_name, '')
                    FROM us_label_chunks
                    WHERE brand_name IS NOT NULL OR generic_name IS NOT NULL
                    """
                ).fetchall()

        rows = self._run_query(_op)
        return [
            {"region": "US", "brand_name": row[0], "generic_name": row[1], "source": "pgvector"}
            for row in rows
            if row[0] or row[1]
        ]

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        filters = filter_metadata or {}
        invalid = set(filters) - self._FILTER_COLUMNS
        if invalid:
            raise ValueError(f"Unsupported pgvector metadata filters: {invalid}")

        vector = "[" + ",".join(map(str, query_embedding)) + "]"
        conditions: list[str] = []
        filter_params: list[Any] = []
        for column, value in filters.items():
            conditions.append(f"{column} = %s")
            filter_params.append(value)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        def _op(conn: psycopg.Connection) -> list[tuple]:
            with conn.cursor() as cursor:
                # If we have metadata filters, use a two-stage CTE to leverage B-tree indexes
                # first, then sort by vector distance in memory.
                if conditions:
                    query_sql = f"""
                        WITH candidates AS MATERIALIZED (
                            SELECT chunk_id, content, brand_name, generic_name, section, embedding
                            FROM us_label_chunks
                            {where}
                            LIMIT 100
                        )
                        SELECT chunk_id, content, brand_name, generic_name, section,
                               1 - (embedding <=> %s::vector) AS score
                        FROM candidates
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    """
                    params = [*filter_params, vector, vector, top_k]
                else:
                    query_sql = """
                        SELECT chunk_id, content, brand_name, generic_name, section,
                               1 - (embedding <=> %s::vector) AS score
                        FROM us_label_chunks
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    """
                    params = [vector, vector, top_k]

                return cursor.execute(query_sql, params).fetchall()

        rows = self._run_query(_op)
        return [
            {
                "id": row[0],
                "text": row[1],
                "metadata": {
                    "brand_name": row[2],
                    "generic_name": row[3],
                    "section": row[4],
                },
                "score": float(row[5]),
            }
            for row in rows
        ]

    def close(self) -> None:
        while True:
            try:
                conn = self._pool.get_nowait()
                conn.close()
            except queue.Empty:
                break
            except Exception as exc:
                logger.warning("Error closing pooled pgvector connection: %s", exc)

    def search_multi_section(
        self,
        query_embedding: list[float],
        drug_names: list[str],
        sections: list[str],
        top_k_per_section: int = 1,
    ) -> list[dict[str, Any]]:
        """Retrieve the best chunk for each section in a single fast query.

        Uses MATERIALIZED CTEs per section to filter rows instantly via B-Tree
        indexes on brand_name/generic_name, then sorts only the filtered rows by
        vector similarity.
        """
        if not drug_names or not sections:
            return []

        vector = "[" + ",".join(map(str, query_embedding)) + "]"

        # Build name clauses: (brand_name = %s OR generic_name = %s ...)
        # Exact match (upper-cased) uses the B-tree index directly.
        name_clauses: list[str] = []
        name_params: list[Any] = []
        for name in drug_names:
            clean_name = name.strip().upper()
            name_clauses.append("brand_name = %s")
            name_params.append(clean_name)
            name_clauses.append("generic_name = %s")
            name_params.append(clean_name)
        name_filter = "(" + " OR ".join(name_clauses) + ")"

        subqueries: list[str] = []
        all_params: list[Any] = []
        for section in sections:
            sq = f"""
                (WITH candidates AS MATERIALIZED (
                    SELECT chunk_id, content, brand_name, generic_name, section, embedding
                    FROM us_label_chunks
                    WHERE section = %s AND {name_filter}
                    LIMIT 50
                )
                SELECT chunk_id, content, brand_name, generic_name, section,
                       1 - (embedding <=> %s::vector) AS score
                FROM candidates
                ORDER BY embedding <=> %s::vector
                LIMIT %s)
            """
            subqueries.append(sq)
            all_params.extend([section, *name_params, vector, vector, top_k_per_section])

        full_sql = " UNION ALL ".join(subqueries)

        def _op(conn: psycopg.Connection) -> list[tuple]:
            with conn.cursor() as cursor:
                return cursor.execute(full_sql, all_params).fetchall()

        rows = self._run_query(_op)

        return [
            {
                "id": row[0],
                "text": row[1],
                "metadata": {
                    "brand_name": row[2],
                    "generic_name": row[3],
                    "section": row[4],
                },
                "score": float(row[5]),
            }
            for row in rows
        ]
