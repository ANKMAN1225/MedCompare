from __future__ import annotations

import logging
from fastapi import APIRouter, Depends
from medcompare.config import get_settings
from medcompare.api.schemas import HealthResponse
from medcompare.api.dependencies import get_drug_resolver, get_vector_store, get_graph_engine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/health", tags=["health"])


@router.get("", response_model=HealthResponse)
def check_health(
    vector_store=Depends(get_vector_store),
    graph_engine=Depends(get_graph_engine),
    resolver=Depends(get_drug_resolver),
) -> HealthResponse:
    """Return system status and database counts."""
    status = "ok"
    try:
        vector_count = vector_store.count()
    except Exception as exc:
        logger.warning("Health check vector_store.count() failed: %s", exc)
        vector_count = -1
        status = "degraded"

    return HealthResponse(
        status=status,
        llm_configured=get_settings().gemini_api_key is not None,
        vector_store_count=vector_count,
        graph_node_count=graph_engine.graph.number_of_nodes(),
        graph_edge_count=graph_engine.graph.number_of_edges(),
        drug_catalog_count=len(resolver.catalog),
    )
