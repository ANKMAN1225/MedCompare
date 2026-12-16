from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from medcompare.config import Settings, get_settings
from medcompare.ingestion.http_client import (
    IngestionStats,
    PaginatedAPIClient,
    write_ingestion_log,
    write_jsonl,
)

logger = logging.getLogger(__name__)

# Fields needed for downstream cleaning, NLP, and RAG (Phase 2+).
US_LABEL_FIELDS = [
    "id",
    "set_id",
    "effective_time",
    "version",
    "openfda",
    "brand_name",
    "generic_name",
    "manufacturer_name",
    "indications_and_usage",
    "dosage_and_administration",
    "adverse_reactions",
    "warnings_and_cautions",
    "warnings",
    "drug_interactions",
    "contraindications",
    "description",
    "purpose",
    "active_ingredient",
    "inactive_ingredient",
]


@dataclass
class OpenFDAIngestResult:
    output_path: Path
    log_path: Path
    stats: IngestionStats
    total_available: int | None


class OpenFDAIngestor:
    """Phase 1A: paginated OpenFDA drug label ingestion."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: PaginatedAPIClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or PaginatedAPIClient(
            rate_limit_delay=self.settings.request_delay_seconds,
            timeout=self.settings.request_timeout_seconds,
            max_retries=self.settings.max_retries,
        )

    def _build_initial_url(self, *, limit: int) -> str:
        """Build an unfiltered request for the complete drug-label endpoint.

        Labels without harmonized ``openfda`` brand or generic names are still
        valuable source records.  Do not filter on those optional fields here:
        downstream normalization already handles absent names.
        """
        params: dict[str, Any] = {
            "limit": limit,
        }
        if self.settings.openfda_api_key:
            params["api_key"] = self.settings.openfda_api_key
        return self.client.merge_query_params(self.settings.openfda_base_url, params)

    def iter_records(
        self,
        *,
        limit: int = 100,
        max_records: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        url = self._build_initial_url(limit=limit)
        records_yielded = 0
        self._pages_fetched = 0
        self._last_meta = {}

        while url:
            payload, response = self.client.get_json(url)
            self._last_meta = payload.get("meta", {})
            self._pages_fetched += 1
            results = payload.get("results", [])

            for raw in results:
                if max_records is not None and records_yielded >= max_records:
                    return
                yield self._normalize_record(raw)
                records_yielded += 1

            url = self.client.extract_next_url(response.headers.get("Link"))
            if url and max_records is not None and records_yielded >= max_records:
                return

    def _normalize_record(self, raw: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = {"region": "US", "source": "openfda"}
        for field_name in US_LABEL_FIELDS:
            if field_name in raw:
                normalized[field_name] = raw[field_name]

        openfda = raw.get("openfda") or {}
        if "brand_name" not in normalized and openfda.get("brand_name"):
            normalized["brand_name"] = openfda["brand_name"]
        if "generic_name" not in normalized and openfda.get("generic_name"):
            normalized["generic_name"] = openfda["generic_name"]
        if "manufacturer_name" not in normalized and openfda.get("manufacturer_name"):
            normalized["manufacturer_name"] = openfda["manufacturer_name"]

        return normalized

    def ingest(
        self,
        *,
        output_dir: Path | None = None,
        limit: int = 100,
        max_records: int | None = None,
        resume: bool = False,
    ) -> OpenFDAIngestResult:
        output_dir = output_dir or (self.settings.data_dir / "raw" / "us")
        output_path = output_dir / "openfda_labels.jsonl"
        log_path = output_dir / "ingestion_log.json"

        if output_path.exists() and not resume:
            output_path.unlink()

        stats = IngestionStats()
        batch: list[dict[str, Any]] = []
        batch_size = 100

        try:
            for record in self.iter_records(limit=limit, max_records=max_records):
                batch.append(record)
                if len(batch) >= batch_size:
                    stats.records_written += write_jsonl(batch, output_path)
                    batch.clear()

            if batch:
                stats.records_written += write_jsonl(batch, output_path)

            stats.pages_fetched = getattr(self, "_pages_fetched", 0)
        except Exception as exc:
            stats.errors.append(str(exc))
            logger.exception("OpenFDA ingestion failed")
            raise
        finally:
            stats.finish()

        total_available = None
        if hasattr(self, "_last_meta"):
            total_available = (
                self._last_meta.get("results", {}).get("total")
                if isinstance(self._last_meta.get("results"), dict)
                else None
            )

        write_ingestion_log(
            log_path,
            {
                "source": "openfda",
                "region": "US",
                "output_path": str(output_path),
                "limit_per_page": limit,
                "max_records": max_records,
                "total_available": total_available,
                **stats.to_dict(),
            },
        )

        return OpenFDAIngestResult(
            output_path=output_path,
            log_path=log_path,
            stats=stats,
            total_available=total_available,
        )

    def fetch_page_count(self) -> int | None:
        payload, _ = self.client.get_json(
            self._build_initial_url(limit=1),
        )
        results_meta = payload.get("meta", {}).get("results", {})
        if isinstance(results_meta, dict):
            return results_meta.get("total")
        return None
