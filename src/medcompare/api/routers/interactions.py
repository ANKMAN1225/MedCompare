from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from medcompare.api.schemas import InteractionRequest, InteractionResponse
from medcompare.api.dependencies import get_drug_resolver, get_rag_engine
from medcompare.canonical.resolver import DrugResolver
from medcompare.rag.engine import RAGEngine

router = APIRouter(prefix="/api/v1/interactions", tags=["interactions"])

@router.post("", response_model=InteractionResponse)
def check_interactions(
    request: InteractionRequest,
    resolver: DrugResolver = Depends(get_drug_resolver),
    rag: RAGEngine = Depends(get_rag_engine)
) -> InteractionResponse:
    """Check for interactions for a single drug or between two drugs."""
    drug_a = request.drug_a.strip() if request.drug_a else None
    drug_b = request.drug_b.strip() if request.drug_b else None
    drug_name = request.drug_name.strip() if request.drug_name else None

    # If single drug provided via drug_a without drug_b
    if not drug_name and drug_a and not drug_b:
        drug_name = drug_a

    if not drug_name and not (drug_a and drug_b):
        raise HTTPException(
            status_code=400, 
            detail="Must provide either 'drug_name' (for all interactions) or both 'drug_a' and 'drug_b' (for direct interactions)."
        )

    # Note: Knowledge graph currently stores entities in lowercase
    if drug_name:
        # Single drug interactions
        drug = drug_name.lower()
        result = rag.get_interactions(drug)
        return InteractionResponse(
            query_type="single",
            answer=result["answer"],
            interactions=result["interactions"],
            graph_path=None
        )
    else:
        # Pair interactions
        result = rag.get_interactions(drug_a.lower(), drug_b.lower()) # type: ignore
        
        return InteractionResponse(
            query_type="pair",
            answer=result["answer"],
            interactions=result["interactions"],
            graph_path=result.get("graph_path")
        )
