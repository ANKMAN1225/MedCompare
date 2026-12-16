from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    openfda_api_key: str | None
    openfda_base_url: str
    abdm_client_id: str | None
    abdm_client_secret: str | None
    abdm_base_url: str
    abdm_session_url: str
    abdm_cm_id: str
    cdci_source_dir: Path
    request_delay_seconds: float
    request_timeout_seconds: int
    max_retries: int
    embedding_model_name: str
    vector_store_dir: Path
    graph_dir: Path
    chunks_file: Path
    gemini_api_key: str | None
    llm_model_name: str
    api_host: str
    api_port: int
    cors_origins: tuple[str, ...] = ("http://localhost:8000", "http://127.0.0.1:8000")


def get_settings() -> Settings:
    data_dir = Path(os.getenv("MEDCOMPARE_DATA_DIR", DEFAULT_DATA_DIR))
    raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
    cors_origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
    return Settings(
        data_dir=data_dir,
        openfda_api_key=os.getenv("OPENFDA_API_KEY") or None,
        openfda_base_url=os.getenv(
            "OPENFDA_BASE_URL", "https://api.fda.gov/drug/label.json"
        ),
        abdm_client_id=os.getenv("ABDM_CLIENT_ID") or None,
        abdm_client_secret=os.getenv("ABDM_CLIENT_SECRET") or None,
        abdm_base_url=os.getenv(
            "ABDM_BASE_URL", "https://drugregistrysbx.abdm.gov.in"
        ),
        abdm_session_url=os.getenv(
            "ABDM_SESSION_URL", "https://dev.abdm.gov.in/gateway/v0.5/sessions"
        ),
        abdm_cm_id=os.getenv("ABDM_CM_ID", "sbx"),
        cdci_source_dir=Path(os.getenv("CDCI_SOURCE_DIR", data_dir / "cdci_source")),
        request_delay_seconds=float(os.getenv("REQUEST_DELAY_SECONDS", "0.25")),
        request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
        max_retries=int(os.getenv("MAX_RETRIES", "5")),
        embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"),
        vector_store_dir=Path(os.getenv("VECTOR_STORE_DIR", data_dir / "processed" / "us" / "vector_store")),
        graph_dir=Path(os.getenv("GRAPH_DIR", data_dir / "processed" / "us" / "graph")),
        chunks_file=Path(os.getenv("CHUNKS_FILE", data_dir / "processed" / "us" / "chunks.jsonl")),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        # Gemini 2.5 Flash is the supported default for this educational MVP.
        llm_model_name=os.getenv("LLM_MODEL_NAME", "gemini-2.5-flash"),
        api_host=os.getenv("API_HOST", "0.0.0.0"),
        api_port=int(os.getenv("API_PORT", "8000")),
        cors_origins=cors_origins,
    )
