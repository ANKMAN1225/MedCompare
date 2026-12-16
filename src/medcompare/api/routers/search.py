from __future__ import annotations

from typing import Any
from fastapi import APIRouter, Depends, Query
from medcompare.api.dependencies import get_drug_resolver
from medcompare.canonical.resolver import DrugResolver

router = APIRouter(prefix="/api/v1/search", tags=["search"])


@router.get("/drugs")
def search_drugs(
    q: str = Query(..., min_length=2, description="Drug name search prefix"),
    limit: int = Query(8, ge=1, le=20),
    resolver: DrugResolver = Depends(get_drug_resolver),
) -> list[dict[str, Any]]:
    """Instant typeahead search across canonical brand and generic drug names."""
    q_clean = q.strip().lower()
    matches = resolver.resolve(q_clean, top_k=limit)

    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for item in matches:
        brand = (item.brand_name or "").strip()
        generic = (item.generic_name or "").strip()
        key = (brand.upper(), generic.upper())
        if key in seen:
            continue
        seen.add(key)

        display_name = brand if brand else generic
        results.append({
            "brand_name": brand,
            "generic_name": generic,
            "display": display_name,
            "subtext": f"Generic: {generic}" if brand and generic and brand.upper() != generic.upper() else "Active Drug",
        })

    return results
