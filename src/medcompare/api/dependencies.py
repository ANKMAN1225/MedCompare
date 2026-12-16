from __future__ import annotations

from typing import Optional, Protocol

from medcompare.canonical.resolver import DrugResolver
from medcompare.embeddings.generator import EmbeddingGenerator
from medcompare.graph.builder import KnowledgeGraphBuilder
from medcompare.graph.query import GraphQueryEngine
from medcompare.rag.engine import RAGEngine

class VectorStore(Protocol):
    def count(self) -> int: ...
    def close(self) -> None: ...


# Global singletons initialized during FastAPI lifespan
_drug_resolver: Optional[DrugResolver] = None
_vector_store: Optional[VectorStore] = None
_graph_engine: Optional[GraphQueryEngine] = None
_rag_engine: Optional[RAGEngine] = None


def get_drug_resolver() -> DrugResolver:
    if _drug_resolver is None:
        raise RuntimeError("DrugResolver is not initialized")
    return _drug_resolver


def get_vector_store() -> VectorStore:
    if _vector_store is None:
        raise RuntimeError("VectorStore is not initialized")
    return _vector_store


def get_graph_engine() -> GraphQueryEngine:
    if _graph_engine is None:
        raise RuntimeError("GraphQueryEngine is not initialized")
    return _graph_engine


def get_rag_engine() -> RAGEngine:
    if _rag_engine is None:
        raise RuntimeError("RAGEngine is not initialized")
    return _rag_engine
