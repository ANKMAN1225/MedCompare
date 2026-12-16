from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# ----------------- Requests -----------------

class ExplainRequest(BaseModel):
    drug_name: str = Field(..., description="The name of the drug to explain (brand or generic).")
    section: Optional[str] = Field(None, description="Optional specific section of the label to query.")

class CompareRequest(BaseModel):
    drug_a: str = Field(..., description="The name of the first drug.")
    drug_b: str = Field(..., description="The name of the second drug.")

class InteractionRequest(BaseModel):
    drug_name: Optional[str] = Field(None, description="The name of a single drug to find all its interactions.")
    drug_a: Optional[str] = Field(None, description="The first drug to check for direct interaction.")
    drug_b: Optional[str] = Field(None, description="The second drug to check for direct interaction.")

# ----------------- Responses -----------------

class SourceChunk(BaseModel):
    chunk_id: str = Field(..., description="The unique ID of the excerpt chunk.")
    section: str = Field(..., description="The section of the FDA label.")
    text: str = Field(..., description="The text content of the excerpt.")
    score: Optional[float] = Field(None, description="Similarity score from vector retrieval.")

class ExplainResponse(BaseModel):
    drug_name: str = Field(..., description="The original queried drug name.")
    resolved_brand: str = Field(..., description="The canonical brand name resolved from the catalog.")
    resolved_generic: str = Field(..., description="The canonical generic name resolved from the catalog.")
    answer: str = Field(..., description="The LLM-generated plain language explanation.")
    sources: List[SourceChunk] = Field(..., description="The excerpts used to generate the answer.")

class CompareResponse(BaseModel):
    drug_a: str = Field(..., description="The first queried drug name.")
    drug_b: str = Field(..., description="The second queried drug name.")
    answer: str = Field(..., description="The LLM-generated comparison table/summary.")
    sources_a: List[SourceChunk] = Field(..., description="Excerpts used for Drug A.")
    sources_b: List[SourceChunk] = Field(..., description="Excerpts used for Drug B.")

class InteractionResponse(BaseModel):
    query_type: str = Field(..., description="'single' or 'pair'")
    answer: str = Field(..., description="LLM summary of the interactions.")
    interactions: List[Dict[str, Any]] = Field(..., description="Raw interaction data from the Knowledge Graph.")
    graph_path: Optional[List[str]] = Field(None, description="Shortest path between two drugs if found.")

class HealthResponse(BaseModel):
    status: str = Field(..., description="Status of the API server.")
    llm_configured: bool = Field(..., description="Whether answer generation has a configured Gemini API key.")
    vector_store_count: int = Field(..., description="Number of embeddings loaded in the vector store.")
    graph_node_count: int = Field(..., description="Number of nodes in the knowledge graph.")
    graph_edge_count: int = Field(..., description="Number of edges in the knowledge graph.")
    drug_catalog_count: int = Field(0, description="Number of canonical drugs loaded in DrugResolver.")
