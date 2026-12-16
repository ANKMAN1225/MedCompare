from __future__ import annotations

import csv
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from medcompare.config import Settings, get_settings
from medcompare.ingestion.http_client import IngestionStats, write_ingestion_log

logger = logging.getLogger(__name__)

# Known CDCI flat-file names (NRCeS 2024 release).
CDCI_FILE_ALIASES = {
    "substance": [
        "substance master.txt",
        "substance_master.txt",
        "substance master.tsv",
    ],
    "generic": [
        "generic master.txt",
        "generic_master.txt",
        "generic master.tsv",
    ],
    "brand": [
        "brand master.txt",
        "brand_master.txt",
        "brand master.tsv",
    ],
    "product_name": [
        "product name master.txt",
        "product_name_master.txt",
    ],
    "supplier": [
        "supplier master.txt",
        "supplier_master.txt",
    ],
    "drug_form": [
        "drug form master.txt",
        "drug_form_master.txt",
    ],
    "route": [
        "route of administration master.txt",
        "route_of_administration_master.txt",
    ],
}

CODE_ALIASES = {"code", "conceptid", "concept_id", "id", "drug_code", "cdci_code"}
NAME_ALIASES = {
    "display",
    "name",
    "description",
    "fullyspecifiedname",
    "fully_specified_name",
    "term",
}
REF_ALIASES = {"reference", "ref", "parent", "generic_code", "substance_code"}


@dataclass
class CDCIIngestResult:
    output_dir: Path
    log_path: Path
    stats: IngestionStats
    tables: dict[str, int]


@dataclass
class CDCIFileSpec:
    table_name: str
    code_column: str
    name_column: str
    reference_columns: list[str] = field(default_factory=list)


class CDCIIngestor:
    """Phase 1B: parse CDCI flat-file TSV masters into normalized JSON tables."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def ingest(
        self,
        *,
        source_dir: Path | None = None,
        output_dir: Path | None = None,
    ) -> CDCIIngestResult:
        source_dir = source_dir or self.settings.cdci_source_dir
        output_dir = output_dir or (self.settings.data_dir / "raw" / "in" / "cdci")
        log_path = output_dir / "ingestion_log.json"

        stats = IngestionStats()
        tables: dict[str, int] = {}

        try:
            for table_name, filenames in CDCI_FILE_ALIASES.items():
                file_path = self._find_file(source_dir, filenames)
                if file_path is None:
                    logger.warning("CDCI file not found for table '%s' in %s", table_name, source_dir)
                    continue

                records = self._parse_master_file(file_path, table_name)
                if not records:
                    stats.errors.append(f"No records parsed from {file_path.name}")
                    continue

                out_path = output_dir / f"{table_name}.jsonl"
                count = self._write_table(records, out_path)
                tables[table_name] = count
                stats.records_written += count
                logger.info("Parsed %s records from %s", count, file_path.name)

            if not tables:
                stats.errors.append(
                    f"No CDCI files found in {source_dir}. "
                    "Download the Flat Files Package from https://nrces.in/services/national-releases"
                )
        except Exception as exc:
            stats.errors.append(str(exc))
            logger.exception("CDCI ingestion failed")
            raise
        finally:
            stats.finish()

        write_ingestion_log(
            log_path,
            {
                "source": "cdci",
                "region": "IN",
                "source_dir": str(source_dir),
                "output_dir": str(output_dir),
                "tables": tables,
                **stats.to_dict(),
            },
        )

        return CDCIIngestResult(
            output_dir=output_dir,
            log_path=log_path,
            stats=stats,
            tables=tables,
        )

    def build_brand_lookup(self, cdci_output_dir: Path) -> list[dict[str, Any]]:
        """Join brand → generic → substance into flat records for Phase 1.5."""
        brands = self._read_jsonl(cdci_output_dir / "brand.jsonl")
        generics = {r["code"]: r for r in self._read_jsonl(cdci_output_dir / "generic.jsonl")}
        substances = {
            r["code"]: r for r in self._read_jsonl(cdci_output_dir / "substance.jsonl")
        }

        joined: list[dict[str, Any]] = []
        for brand in brands:
            generic_code = brand.get("references", {}).get("generic_code")
            generic = generics.get(generic_code or "", {})
            substance_code = generic.get("references", {}).get("substance_code")
            substance = substances.get(substance_code or "", {})

            joined.append(
                {
                    "region": "IN",
                    "source": "cdci",
                    "brand_code": brand.get("code"),
                    "brand_name": brand.get("name"),
                    "generic_code": generic.get("code"),
                    "generic_name": generic.get("name"),
                    "substance_code": substance.get("code"),
                    "substance_name": substance.get("name"),
                }
            )
        return joined

    @staticmethod
    def _find_file(source_dir: Path, candidates: list[str]) -> Path | None:
        if not source_dir.exists():
            return None

        lower_map = {p.name.lower(): p for p in source_dir.rglob("*") if p.is_file()}
        for candidate in candidates:
            if candidate.lower() in lower_map:
                return lower_map[candidate.lower()]
        return None

    def _parse_master_file(self, file_path: Path, table_name: str) -> list[dict[str, Any]]:
        rows = self._read_tsv_rows(file_path)
        if not rows:
            return []

        header = [self._normalize_header(cell) for cell in rows[0]]
        if self._looks_like_header(header):
            data_rows = rows[1:]
        else:
            header = self._default_header(len(rows[0]), table_name)
            data_rows = rows

        spec = self._infer_spec(header, table_name)
        records: list[dict[str, Any]] = []

        for row in data_rows:
            if not any(cell.strip() for cell in row):
                continue
            padded = row + [""] * (len(header) - len(row))
            row_map = dict(zip(header, padded))
            code = self._pick(row_map, spec.code_column, CODE_ALIASES)
            name = self._pick(row_map, spec.name_column, NAME_ALIASES)
            if not code and not name:
                continue

            references: dict[str, str] = {}
            for ref_key, col in zip(
                ["generic_code", "substance_code", "drug_form_code", "supplier_code"],
                spec.reference_columns,
            ):
                value = row_map.get(col, "").strip()
                if value:
                    references[ref_key] = value

            records.append(
                {
                    "region": "IN",
                    "source": "cdci",
                    "table": table_name,
                    "code": code,
                    "name": name,
                    "references": references,
                    "raw": row_map,
                }
            )

        return records

    @staticmethod
    def _read_tsv_rows(file_path: Path) -> list[list[str]]:
        text = file_path.read_text(encoding="utf-8-sig", errors="replace")
        delimiter = "\t" if "\t" in text.splitlines()[0] else ","
        return list(csv.reader(text.splitlines(), delimiter=delimiter))

    @staticmethod
    def _normalize_header(value: str) -> str:
        return re.sub(r"\s+", "_", value.strip().lower())

    @staticmethod
    def _looks_like_header(header: list[str]) -> bool:
        joined = " ".join(header)
        return any(token in joined for token in ("code", "display", "name", "concept"))

    @staticmethod
    def _default_header(width: int, table_name: str) -> list[str]:
        if table_name == "brand" and width >= 2:
            return ["code", "name", "generic_code"]
        if table_name == "generic" and width >= 3:
            return ["code", "name", "substance_code", "drug_form_code"]
        if table_name == "substance" and width >= 2:
            return ["code", "name"]
        return [f"col_{i}" for i in range(width)]

    def _infer_spec(self, header: list[str], table_name: str) -> CDCIFileSpec:
        code_col = next((h for h in header if h in CODE_ALIASES), header[0])
        name_col = next(
            (h for h in header if h in NAME_ALIASES),
            header[1] if len(header) > 1 else header[0],
        )
        ref_cols = [h for h in header if h not in {code_col, name_col}]
        return CDCIFileSpec(
            table_name=table_name,
            code_column=code_col,
            name_column=name_col,
            reference_columns=ref_cols,
        )

    @staticmethod
    def _pick(row_map: dict[str, str], preferred: str, aliases: set[str]) -> str:
        if preferred in row_map and row_map[preferred].strip():
            return row_map[preferred].strip()
        for key, value in row_map.items():
            if key in aliases and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _write_table(records: list[dict[str, Any]], output_path: Path) -> int:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(records)

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
