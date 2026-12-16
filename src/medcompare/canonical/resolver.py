from __future__ import annotations

import difflib
from typing import Any, Iterable

from medcompare.canonical.models import DrugRecord
from medcompare.canonical.normalize import normalize_inn


class DrugResolver:
    """Phase 1.5: Fuzzy brand resolver for US and India regional catalogs."""

    def __init__(self, records: Iterable[dict[str, Any]] | None = None) -> None:
        self.catalog: list[DrugRecord] = []
        self._seen_keys: set[tuple[str, str, str]] = set()
        self._search_index: list[tuple[DrugRecord, str, str, str]] = []
        if records:
            self.load_records(records)

    def load_records(self, records: Iterable[dict[str, Any]]) -> None:
        for item in records:
            region = (item.get("region") or "US").upper()
            brand = item.get("brand_name") or item.get("name") or ""
            if isinstance(brand, list):
                brand = brand[0] if brand else ""
            generic = item.get("generic_name") or item.get("substance_name") or ""
            if isinstance(generic, list):
                generic = generic[0] if generic else ""

            brand = str(brand).strip()
            generic = str(generic).strip()
            if not brand and not generic:
                continue

            dedup_key = (region, brand.upper(), generic.upper())
            if dedup_key in self._seen_keys:
                continue
            self._seen_keys.add(dedup_key)

            inn = normalize_inn(generic or brand)
            drug_id = f"{region.lower()}_{hash(brand + generic) & 0xFFFFFFFF:08x}"

            record = DrugRecord(
                drug_id=drug_id,
                region=region,
                brand_name=brand,
                generic_name=generic,
                inn=inn,
                atc_code=item.get("atc_code"),
                manufacturer=item.get("manufacturer_name"),
                source=item.get("source", ""),
                external_ids={"external_id": item.get("external_id") or item.get("id")},
            )
            self.catalog.append(record)
            self._search_index.append(
                (record, brand.lower(), generic.lower(), inn.lower())
            )

    def resolve(self, query: str, region: str = "US", top_k: int = 5) -> list[DrugRecord]:
        query_clean = query.strip().lower()
        if not query_clean or top_k <= 0:
            return []
        region_upper = region.upper()

        candidates = [entry for entry in self._search_index if entry[0].region == region_upper]
        if not candidates:
            # Fall back to whole catalog if no region match
            candidates = self._search_index

        # Fast path: exact or prefix matches first to avoid scanning SequenceMatcher
        # across tens of thousands of entries when exact/prefix hits exist.
        exact_or_prefix: list[tuple[float, DrugRecord]] = []
        for record, b_low, g_low, i_low in candidates:
            if query_clean == b_low or query_clean == g_low or query_clean == i_low:
                exact_or_prefix.append((2.0, record))
            elif (
                b_low.startswith(query_clean)
                or g_low.startswith(query_clean)
                or i_low.startswith(query_clean)
            ):
                exact_or_prefix.append((1.5, record))

        if len(exact_or_prefix) >= top_k:
            exact_or_prefix.sort(key=lambda x: (-x[0], len(x[1].brand_name or x[1].generic_name)))
            return [r for _, r in exact_or_prefix[:top_k]]

        scored: list[tuple[float, DrugRecord]] = list(exact_or_prefix)
        seen_ids = {r.drug_id for _, r in exact_or_prefix}

        for record, b_low, g_low, i_low in candidates:
            if record.drug_id in seen_ids:
                continue
            if query_clean in b_low or query_clean in g_low or query_clean in i_low:
                scored.append((1.1, record))
                continue
            brand_score = difflib.SequenceMatcher(None, query_clean, b_low).ratio() if b_low else 0.0
            generic_score = difflib.SequenceMatcher(None, query_clean, g_low).ratio() if g_low else 0.0
            inn_score = difflib.SequenceMatcher(None, query_clean, i_low).ratio() if i_low else 0.0
            best_score = max(brand_score, generic_score, inn_score)
            if best_score > 0.4:
                scored.append((best_score, record))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]
