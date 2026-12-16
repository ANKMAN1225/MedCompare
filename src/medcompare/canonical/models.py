from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DrugRecord:
    """Canonical drug representation across US and India regions."""

    drug_id: str
    region: str  # "US" or "IN"
    brand_name: str
    generic_name: str
    inn: str  # Normalized International Nonproprietary Name
    atc_code: str | None = None
    manufacturer: str | None = None
    source: str = ""  # "openfda", "abdm", or "cdci"
    external_ids: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drug_id": self.drug_id,
            "region": self.region,
            "brand_name": self.brand_name,
            "generic_name": self.generic_name,
            "inn": self.inn,
            "atc_code": self.atc_code,
            "manufacturer": self.manufacturer,
            "source": self.source,
            "external_ids": self.external_ids,
        }
