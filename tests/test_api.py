import json
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient

import medcompare.api.dependencies as deps
from medcompare.api.app import create_app
from medcompare.canonical.resolver import DrugResolver
from medcompare.graph.builder import KnowledgeGraphBuilder
from medcompare.graph.query import GraphQueryEngine
from medcompare.rag.engine import RAGEngine
from medcompare.rag.llm_client import LLMClient


class _FakeVectorStore:
    def count(self) -> int:
        return 42

    def search(self, *_args, **_kwargs):
        return [
            {
                "id": "ibu_1",
                "text": "Ibuprofen is an NSAID used for pain and fever.",
                "metadata": {"section": "indications_and_usage"},
                "score": 0.92,
            }
        ]

    def close(self) -> None:
        pass


class _FakeEmbeddings:
    def embed_text(self, _text: str):
        return [0.1, 0.2, 0.3]


class _FakeLLM:
    def generate(self, _prompt: str, **_kwargs) -> str:
        return "Ibuprofen reduces pain and inflammation."


def _build_test_client(llm_client=None) -> TestClient:
    app = create_app()
    # Bypass lifespan by clearing lifespan and wiring dependencies directly
    app.router.lifespan_context = None

    resolver = DrugResolver(
        [
            {"region": "US", "brand_name": "ADVIL", "generic_name": "IBUPROFEN"},
            {"region": "US", "brand_name": "TYLENOL", "generic_name": "ACETAMINOPHEN"},
        ]
    )
    builder = KnowledgeGraphBuilder()
    builder.add_node("ibuprofen", label="Ibuprofen", node_type="Drug")
    builder.add_node("aspirin", label="Aspirin", node_type="Drug")
    builder.add_edge("ibuprofen", "aspirin", "INTERACTS_WITH", metadata={"relation": "INTERACTS_WITH"})
    graph_engine = GraphQueryEngine(builder)

    deps._drug_resolver = resolver
    deps._vector_store = _FakeVectorStore()
    deps._graph_engine = graph_engine
    deps._rag_engine = RAGEngine(
        vector_store=deps._vector_store,
        embedding_generator=_FakeEmbeddings(),
        graph_engine=graph_engine,
        llm_client=llm_client or _FakeLLM(),
    )
    return TestClient(app)


def test_health_and_search_endpoints():
    client = _build_test_client()
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["vector_store_count"] == 42
    assert body["drug_catalog_count"] == 2

    search = client.get("/api/v1/search/drugs", params={"q": "adv"})
    assert search.status_code == 200
    assert search.json()[0]["brand_name"] == "ADVIL"


def test_explain_compare_and_interactions_endpoints():
    client = _build_test_client()

    explain = client.post("/api/v1/explain", json={"drug_name": "Advil"})
    assert explain.status_code == 200
    assert "doctor or pharmacist" in explain.json()["answer"].lower()
    assert len(explain.json()["sources"]) == 1

    compare = client.post("/api/v1/compare", json={"drug_a": "Advil", "drug_b": "Tylenol"})
    assert compare.status_code == 200
    assert compare.json()["drug_a"] == "Advil"

    interactions = client.post(
        "/api/v1/interactions", json={"drug_a": "ibuprofen", "drug_b": "aspirin"}
    )
    assert interactions.status_code == 200
    assert len(interactions.json()["interactions"]) == 1


def test_missing_drug_and_missing_llm_key():
    client = _build_test_client(llm_client=LLMClient(api_key=None))

    not_found = client.post("/api/v1/explain", json={"drug_name": "NonExistentDrugXYZ"})
    assert not_found.status_code == 404

    no_key = client.post("/api/v1/explain", json={"drug_name": "Advil"})
    assert no_key.status_code == 503


def test_concurrent_requests_for_small_team():
    client = _build_test_client()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: client.post("/api/v1/explain", json={"drug_name": "Advil"}).status_code,
                range(8),
            )
        )
    assert all(code == 200 for code in results)
