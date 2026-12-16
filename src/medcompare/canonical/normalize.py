from __future__ import annotations

import re

# Cross-regional INN synonym mapping (e.g. USAN / regional trade names -> official INN)
INN_SYNONYM_MAP: dict[str, str] = {
    "acetaminophen": "paracetamol",
    "paracetamol": "paracetamol",
    "tylenol": "paracetamol",
    "dolo": "paracetamol",
    "crocin": "paracetamol",
    "calpol": "paracetamol",
    "albuterol": "salbutamol",
    "salbutamol": "salbutamol",
    "meperidine": "pethidine",
    "pethidine": "pethidine",
    "lignocaine": "lidocaine",
    "lidocaine": "lidocaine",
    "glibenclamide": "glyburide",
    "glyburide": "glyburide",
}


def normalize_inn(name: str) -> str:
    """Normalize drug generic/brand name to its official INN identifier."""
    if not name:
        return ""

    clean_name = re.sub(r"\s+", " ", name.strip().lower())
    clean_name = re.sub(r"\b(tablet|capsule|syrup|injection|mg|ml|650|500|400|200)\b", "", clean_name).strip()

    return INN_SYNONYM_MAP.get(clean_name, clean_name)
