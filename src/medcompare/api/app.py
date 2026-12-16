from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from pathlib import Path
from fastapi import FastAPI
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import json

from medcompare.config import get_settings
from medcompare.canonical.resolver import DrugResolver
from medcompare.vector_store.store import LocalVectorStore
from medcompare.vector_store.pgvector_store import PgVectorStore
from medcompare.embeddings.generator import EmbeddingGenerator
from medcompare.graph.builder import KnowledgeGraphBuilder
from medcompare.graph.query import GraphQueryEngine
from medcompare.rag.llm_client import LLMClient
from medcompare.rag.llm_client import LLMUnavailableError
from medcompare.rag.engine import RAGEngine
import medcompare.api.dependencies as deps

from medcompare.api.routers import health, explain, compare, interactions, search

logger = logging.getLogger(__name__)

def load_drug_resolver(settings, vector_store=None) -> DrugResolver:
    resolver = DrugResolver()
    catalog_json = settings.chunks_file.parent / "catalog.json"
    if catalog_json.exists():
        logger.info("Loading canonical catalog from %s...", catalog_json)
        with open(catalog_json, "r", encoding="utf-8") as f:
            resolver.load_records(json.load(f))
        logger.info("Loaded %d canonical drug records.", len(resolver.catalog))
        return resolver

    if vector_store is not None and hasattr(vector_store, "get_catalog_pairs"):
        try:
            logger.info("Loading canonical catalog from PostgreSQL vector store...")
            resolver.load_records(vector_store.get_catalog_pairs())
            logger.info("Loaded %d canonical drug records from pgvector.", len(resolver.catalog))
            return resolver
        except Exception as exc:
            logger.warning("Failed to load catalog from pgvector: %s", exc)

    cleaned_path = settings.chunks_file.parent / "cleaned_labels.jsonl"
    if cleaned_path.exists():
        logger.info("Streaming canonical catalog from %s...", cleaned_path)
        def _iter_lightweight_records():
            with open(cleaned_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                    except Exception:
                        continue
                    brand = data.get("brand_name")
                    generic = data.get("generic_name")
                    if brand or generic:
                        yield {
                            "region": data.get("region", "US"),
                            "brand_name": brand,
                            "generic_name": generic,
                            "source": data.get("source", "openfda"),
                        }

        resolver.load_records(_iter_lightweight_records())
        logger.info("Loaded %d canonical drug records.", len(resolver.catalog))
    return resolver

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load core machine learning models and data structures into memory on startup."""
    settings = get_settings()
    logger.info("Initializing MedCompare Core Services...")
    
    try:
        # 1. Load Vector Store
        if os.getenv("PGVECTOR_HOST") and os.getenv("PGVECTOR_PASSWORD"):
            logger.info("Loading AWS RDS pgvector store")
            deps._vector_store = PgVectorStore()
        else:
            logger.info(f"Loading local vector store from {settings.vector_store_dir}")
            deps._vector_store = LocalVectorStore(settings.vector_store_dir)
        
        # 2. Load Embedding Generator
        logger.info(f"Loading embedding model: {settings.embedding_model_name}")
        embed_gen = EmbeddingGenerator(model_name=settings.embedding_model_name)
        
        # 3. Load Knowledge Graph
        logger.info(f"Loading knowledge graph from {settings.graph_dir}")
        builder = KnowledgeGraphBuilder()
        graph_json = settings.graph_dir / "knowledge_graph.json"
        if graph_json.exists():
            # Basic loading of graph JSON
            with open(graph_json, "r", encoding="utf-8") as f:
                g_data = json.load(f)
                for node in g_data.get("nodes", []):
                    builder.add_node(node["id"], label=node.get("label", ""), node_type=node.get("type", ""))
                for edge in g_data.get("edges", []):
                    edge_meta = {k: v for k, v in edge.items() if k not in ["source", "target", "key"]}
                    builder.add_edge(edge["source"], edge["target"], edge.get("key", ""), metadata=edge_meta)
        deps._graph_engine = GraphQueryEngine(builder)
        
        # 4. Load Drug Resolver
        deps._drug_resolver = load_drug_resolver(settings, deps._vector_store)
        
        # 5. Initialize RAG Engine
        logger.info("Initializing LLM client and RAG Engine...")
        llm_client = LLMClient(api_key=settings.gemini_api_key, model_name=settings.llm_model_name)
        deps._rag_engine = RAGEngine(
            vector_store=deps._vector_store,
            embedding_generator=embed_gen,
            graph_engine=deps._graph_engine,
            llm_client=llm_client
        )
        
        logger.info("Startup complete. MedCompare API is ready.")
        yield
        
    finally:
        # Cleanup code if needed on shutdown
        logger.info("Shutting down MedCompare services...")
        if deps._vector_store and hasattr(deps._vector_store, "close"):
            try:
                deps._vector_store.close()
            except Exception as e:
                logger.warning(f"Error closing vector store: {e}")
        deps._vector_store = None
        deps._graph_engine = None
        deps._drug_resolver = None
        deps._rag_engine = None


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="MedCompare API",
        description="AI-powered drug comparison, explanation, and interactions API.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(LLMUnavailableError)
    async def llm_unavailable_handler(_: Request, exc: LLMUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    cors_origins = list(get_settings().cors_origins)
    allow_credentials = "*" not in cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    
    app.include_router(health.router)
    app.include_router(explain.router)
    app.include_router(compare.router)
    app.include_router(interactions.router)
    app.include_router(search.router)
    
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")

    return app
