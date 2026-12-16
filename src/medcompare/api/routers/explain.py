from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from medcompare.api.schemas import ExplainRequest, ExplainResponse
from medcompare.api.dependencies import get_drug_resolver, get_rag_engine
from medcompare.canonical.resolver import DrugResolver
from medcompare.rag.engine import RAGEngine

router = APIRouter(prefix="/api/v1/explain", tags=["explain"])

@router.post("", response_model=ExplainResponse)
def explain_drug(
    request: ExplainRequest,
    resolver: DrugResolver = Depends(get_drug_resolver),
    rag: RAGEngine = Depends(get_rag_engine)
) -> ExplainResponse:
    """Generate a plain-language explanation of a drug based on its FDA label."""
    # 1. Resolve drug name
    resolved = resolver.resolve(request.drug_name, top_k=1)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Drug '{request.drug_name}' not found in catalog.")
    
    drug = resolved[0]
    
    # 2. Run RAG
    # We pass the generic name as fallback is handled in RAGEngine
    search_name = drug.brand_name or drug.generic_name
    
    result = rag.explain(
        drug_name=search_name,
        section=request.section,
        generic_name=drug.generic_name,
    )
    
    return ExplainResponse(
        drug_name=request.drug_name,
        resolved_brand=drug.brand_name,
        resolved_generic=drug.generic_name,
        answer=result["answer"],
        sources=result["sources"]
    )
