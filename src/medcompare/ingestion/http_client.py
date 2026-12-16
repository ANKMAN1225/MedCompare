from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests

logger = logging.getLogger(__name__)

NEXT_LINK_PATTERN = re.compile(r'<([^>]+)>\s*;\s*rel="next"')


@dataclass
class IngestionStats:
    records_written: int = 0
    pages_fetched: int = 0
    errors: list[str] = field(default_factory=list)
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    finished_at: str | None = None

    def finish(self) -> None:
        self.finished_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "records_written": self.records_written,
            "pages_fetched": self.pages_fetched,
            "errors": self.errors,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class PaginatedAPIClient:
    """Shared HTTP client with retries, rate limiting, and Link-header pagination."""

    def __init__(
        self,
        *,
        rate_limit_delay: float = 0.25,
        timeout: int = 60,
        max_retries: int = 5,
        session: requests.Session | None = None,
    ) -> None:
        self.rate_limit_delay = rate_limit_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or requests.Session()

    def get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], requests.Response]:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            time.sleep(self.rate_limit_delay)
            try:
                response = self.session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.timeout,
                )

                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", "5"))
                    logger.warning(
                        "Rate limited (429). Sleeping %s seconds (attempt %s/%s).",
                        retry_after,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(retry_after)
                    continue

                response.raise_for_status()
                return response.json(), response
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_error = exc
                backoff = min(2**attempt, 30)
                logger.warning(
                    "Request failed (%s/%s): %s. Retrying in %ss.",
                    attempt,
                    self.max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

        assert last_error is not None
        raise last_error

    def post_json(
        self,
        url: str,
        *,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            time.sleep(self.rate_limit_delay)
            try:
                response = self.session.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", "5"))
                    time.sleep(retry_after)
                    continue
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_error = exc
                time.sleep(min(2**attempt, 30))

        assert last_error is not None
        raise last_error

    @staticmethod
    def extract_next_url(link_header: str | None) -> str | None:
        if not link_header:
            return None
        match = NEXT_LINK_PATTERN.search(link_header)
        return match.group(1) if match else None

    @staticmethod
    def merge_query_params(url: str, extra: dict[str, Any]) -> str:
        parsed = urlparse(url)
        current = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
        current.update({k: str(v) for k, v in extra.items() if v is not None})
        query = "&".join(f"{k}={requests.utils.quote(str(v))}" for k, v in current.items())
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}?{query}"


def write_jsonl(
    records: list[dict[str, Any]],
    output_path: Path,
    *,
    max_lock_retries: int = 6,
) -> int:
    """Append records to JSONL, tolerating short-lived Windows file locks.

    Editors, antivirus scanners, and status checks can briefly hold an
    exclusive read handle on a file.  Retrying the whole append operation is
    safe here because a PermissionError is expected while opening the file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(max_lock_retries + 1):
        try:
            with output_path.open("a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            return len(records)
        except PermissionError:
            if attempt == max_lock_retries:
                raise
            delay = min(2**attempt, 15)
            logger.warning(
                "Output file is temporarily locked; retrying in %ss "
                "(%s/%s).",
                delay,
                attempt + 1,
                max_lock_retries,
            )
            time.sleep(delay)

    # The loop either returns after a successful write or re-raises above.
    raise AssertionError("unreachable")


def write_ingestion_log(log_path: Path, payload: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
