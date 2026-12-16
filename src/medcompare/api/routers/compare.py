from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from medcompare.api.schemas import CompareRequest, CompareResponse
from medcompare.api.dependencies import get_drug_resolver, get_rag_engine
from medcompare.canonical.resolver import DrugResolver
from medcompare.rag.engine import RAGEngine

router = APIRouter(prefix="/api/v1/compare", tags=["compare"])

@router.post("", response_model=CompareResponse)
def compare_drugs(
    request: CompareRequest,
    resolver: DrugResolver = Depends(get_drug_resolver),
    rag: RAGEngine = Depends(get_rag_engine)
) -> CompareResponse:
    """Generate a side-by-side comparison of two drugs."""
    # 1. Resolve drug names
    res_a = resolver.resolve(request.drug_a, top_k=1)
    res_b = resolver.resolve(request.drug_b, top_k=1)

    if not res_a:
        raise HTTPException(status_code=404, detail=f"Drug A '{request.drug_a}' not found in catalog.")
    if not res_b:
        raise HTTPException(status_code=404, detail=f"Drug B '{request.drug_b}' not found in catalog.")

    drug_a = res_a[0]
    drug_b = res_b[0]

    # Use the user's original input as the display name (cleaner) but pass the
    # resolved generic name so the retrieval engine can fall back to the active
    # ingredient when the brand name returns zero chunks (e.g. "Ibuprofen Dye Free").
    display_a = request.drug_a
    display_b = request.drug_b

    # 2. Run RAG with brand + generic fallback
    result = rag.compare(
        drug_a=display_a,
        drug_b=display_b,
        generic_a=drug_a.generic_name,
        generic_b=drug_b.generic_name,
    )

    return CompareResponse(
        drug_a=display_a,
        drug_b=display_b,
        answer=result["answer"],
        sources_a=result["sources_a"],
        sources_b=result["sources_b"],
    )
