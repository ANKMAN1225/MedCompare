from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medcompare.config import Settings, get_settings
from medcompare.ingestion.http_client import (
    IngestionStats,
    PaginatedAPIClient,
    write_ingestion_log,
    write_jsonl,
)

logger = logging.getLogger(__name__)


@dataclass
class ABDMIngestResult:
    output_path: Path
    log_path: Path
    stats: IngestionStats
    skipped: bool
    skip_reason: str | None = None


class ABDMIngestor:
    """
    Phase 1B: ABDM Drug Registry sandbox ingestion.

    Requires sandbox credentials (ABDM_CLIENT_ID, ABDM_CLIENT_SECRET).
    Search endpoints are configurable because public OpenAPI docs are limited.
    """

    DEFAULT_SEARCH_PATH = "/dr/v3/search/medicines"

    def __init__(
        self,
        settings: Settings | None = None,
        client: PaginatedAPIClient | None = None,
        search_path: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or PaginatedAPIClient(
            rate_limit_delay=self.settings.request_delay_seconds,
            timeout=self.settings.request_timeout_seconds,
            max_retries=self.settings.max_retries,
        )
        self.search_path = search_path or self.DEFAULT_SEARCH_PATH
        self._access_token: str | None = None

    @property
    def credentials_configured(self) -> bool:
        return bool(self.settings.abdm_client_id and self.settings.abdm_client_secret)

    def ingest(
        self,
        *,
        output_dir: Path | None = None,
        page_size: int = 100,
        max_records: int | None = None,
        query: str = "",
    ) -> ABDMIngestResult:
        output_dir = output_dir or (self.settings.data_dir / "raw" / "in" / "abdm")
        output_path = output_dir / "abdm_registry.jsonl"
        log_path = output_dir / "ingestion_log.json"
        stats = IngestionStats()

        if not self.credentials_configured:
            stats.finish()
            reason = (
                "ABDM credentials not configured. Set ABDM_CLIENT_ID and "
                "ABDM_CLIENT_SECRET in .env (register at https://sandbox.abdm.gov.in)."
            )
            write_ingestion_log(
                log_path,
                {
                    "source": "abdm",
                    "region": "IN",
                    "skipped": True,
                    "skip_reason": reason,
                    **stats.to_dict(),
                },
            )
            logger.warning(reason)
            return ABDMIngestResult(
                output_path=output_path,
                log_path=log_path,
                stats=stats,
                skipped=True,
                skip_reason=reason,
            )

        if output_path.exists():
            output_path.unlink()

        try:
            token = self._authenticate()
            records_written = 0
            page = 1

            while True:
                batch = self._fetch_page(
                    token=token,
                    page=page,
                    page_size=page_size,
                    query=query,
                )
                stats.pages_fetched += 1

                if not batch:
                    break

                if max_records is not None:
                    remaining = max_records - records_written
                    batch = batch[:remaining]

                records_written += write_jsonl(batch, output_path)
                stats.records_written = records_written

                if max_records is not None and records_written >= max_records:
                    break
                if len(batch) < page_size:
                    break
                page += 1

        except Exception as exc:
            stats.errors.append(str(exc))
            logger.exception("ABDM ingestion failed")
            raise
        finally:
            stats.finish()

        write_ingestion_log(
            log_path,
            {
                "source": "abdm",
                "region": "IN",
                "output_path": str(output_path),
                "page_size": page_size,
                "max_records": max_records,
                "query": query,
                "skipped": False,
                **stats.to_dict(),
            },
        )

        return ABDMIngestResult(
            output_path=output_path,
            log_path=log_path,
            stats=stats,
            skipped=False,
        )

    def _authenticate(self) -> str:
        if self._access_token:
            return self._access_token

        payload = {
            "clientId": self.settings.abdm_client_id,
            "clientSecret": self.settings.abdm_client_secret,
            "grantType": "client_credentials",
        }
        headers = {
            "Content-Type": "application/json",
            "REQUEST-ID": str(uuid.uuid4()),
            "TIMESTAMP": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "X-CM-ID": self.settings.abdm_cm_id,
        }

        response = self.client.post_json(
            self.settings.abdm_session_url,
            payload=payload,
            headers=headers,
        )
        token = response.get("accessToken") or response.get("access_token")
        if not token:
            raise RuntimeError(f"ABDM auth response missing access token: {response}")
        self._access_token = token
        return token

    def _fetch_page(
        self,
        *,
        token: str,
        page: int,
        page_size: int,
        query: str,
    ) -> list[dict[str, Any]]:
        url = f"{self.settings.abdm_base_url.rstrip('/')}{self.search_path}"
        headers = {
            "Authorization": f"Bearer {token}",
            "REQUEST-ID": str(uuid.uuid4()),
            "TIMESTAMP": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "X-CM-ID": self.settings.abdm_cm_id,
        }
        params: dict[str, Any] = {"page": page, "limit": page_size}
        if query:
            params["q"] = query

        payload, _ = self.client.get_json(url, params=params, headers=headers)
        raw_records = (
            payload.get("data")
            or payload.get("results")
            or payload.get("medicines")
            or payload.get("content")
            or []
        )
        return [self._normalize_record(item) for item in raw_records]

    def _normalize_record(self, raw: dict[str, Any]) -> dict[str, Any]:
        brand_name = (
            raw.get("brandName")
            or raw.get("brand_name")
            or raw.get("productName")
            or raw.get("name")
        )
        generic_name = (
            raw.get("genericName")
            or raw.get("generic_name")
            or raw.get("generic")
        )
        substance = raw.get("substance") or raw.get("substanceName")
        manufacturer = raw.get("manufacturer") or raw.get("manufacturerName")

        return {
            "region": "IN",
            "source": "abdm",
            "external_id": raw.get("id") or raw.get("drugCode") or raw.get("code"),
            "brand_name": brand_name,
            "generic_name": generic_name,
            "substance_name": substance,
            "manufacturer_name": manufacturer,
            "atc_code": raw.get("atcCode") or raw.get("atc_code"),
            "raw": raw,
        }

    @staticmethod
    def load_fixture(fixture_path: Path, output_path: Path) -> int:
        """Load bundled sample ABDM records for local development without API access."""
        records = json.loads(fixture_path.read_text(encoding="utf-8"))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(records)
