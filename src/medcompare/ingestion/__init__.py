# US track — always available
from medcompare.ingestion.openfda import OpenFDAIngestor, OpenFDAIngestResult

__all__ = [
    "OpenFDAIngestor",
    "OpenFDAIngestResult",
]

# India track — imported lazily to avoid errors when ABDM/CDCI credentials
# are not configured. Import directly:
#   from medcompare.ingestion.abdm import ABDMIngestor
#   from medcompare.ingestion.cdci import CDCIIngestor
