from __future__ import annotations

import html
import re
from typing import Any


def strip_html(text: str) -> str:
    """Strip HTML tags and unescape HTML entities from text."""
    if not text:
        return ""
    # Unescape entities (e.g., &amp; -> &, &lt; -> <)
    text = html.unescape(text)
    # Remove HTML tags using regex
    clean_text = re.sub(r"<[^>]+>", " ", text)
    # Normalize excessive whitespace/newlines
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    return clean_text


def clean_text_list(items: list[str] | str | None) -> list[str]:
    """Clean a list of text strings or a single string."""
    if not items:
        return []
    if isinstance(items, str):
        items = [items]
    
    cleaned_items: list[str] = []
    for item in items:
        cleaned = strip_html(item)
        if cleaned:
            cleaned_items.append(cleaned)
    return cleaned_items


def clean_label_record(record: dict[str, Any]) -> dict[str, Any]:
    """Clean a single raw OpenFDA label record."""
    cleaned: dict[str, Any] = {
        "id": record.get("id"),
        "set_id": record.get("set_id"),
        "region": record.get("region", "US"),
        "source": record.get("source", "openfda"),
        "effective_time": record.get("effective_time"),
    }

    # Clean brand, generic, and manufacturer names
    brand_names = clean_text_list(record.get("brand_name"))
    generic_names = clean_text_list(record.get("generic_name"))
    manufacturer = clean_text_list(record.get("manufacturer_name"))

    cleaned["brand_name"] = brand_names[0] if brand_names else None
    cleaned["generic_name"] = generic_names[0] if generic_names else None
    cleaned["manufacturer_name"] = manufacturer[0] if manufacturer else None

    # Clean medical section fields
    sections = [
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

    cleaned_sections: dict[str, str] = {}
    for section_key in sections:
        val = record.get(section_key)
        if val:
            cleaned_list = clean_text_list(val)
            if cleaned_list:
                cleaned_sections[section_key] = " ".join(cleaned_list)

    cleaned["sections"] = cleaned_sections
    return cleaned
