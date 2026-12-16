import json
import tempfile
from pathlib import Path

from medcompare.graph.builder import KnowledgeGraphBuilder
from medcompare.graph.query import GraphQueryEngine


def test_builder_add_nodes_and_edges():
    builder = KnowledgeGraphBuilder()
    builder.add_node("acetaminophen", label="Acetaminophen", node_type="Drug")
    builder.add_node("alcohol", label="Alcohol", node_type="Substance")
    builder.add_edge(
        source_id="acetaminophen",
        target_id="alcohol",
        relation_type="CONTRAINDICATED_WITH",
        metadata={"risk": "high"}
    )

    stats = builder.get_summary_stats()
    assert stats["num_nodes"] == 2
    assert stats["num_edges"] == 1
    assert stats["node_types"]["Drug"] == 1
    assert stats["edge_types"]["CONTRAINDICATED_WITH"] == 1


def test_builder_load_from_jsonl():
    sample_records = [
        {
            "source_entity": "Tylenol",
            "source_type": "Drug",
            "relation_type": "MAY_INCREASE_RISK_OF",
            "target_entity": "Liver Damage",
            "target_type": "AdverseEffect",
            "section": "warnings"
        },
        {
            "source_entity": "Tylenol",
            "source_type": "Drug",
            "relation_type": "INTERACTS_WITH",
            "target_entity": "Warfarin",
            "target_type": "Drug",
            "section": "drug_interactions"
        }
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        jsonl_path = Path(tmp_dir) / "extracted_relations.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for rec in sample_records:
                f.write(json.dumps(rec) + "\n")

        builder = KnowledgeGraphBuilder()
        count = builder.load_from_extracted_relations(jsonl_path)

        assert count == 2
        assert builder.graph.number_of_nodes() == 3
        assert builder.graph.number_of_edges() == 2


def test_graph_query_engine():
    builder = KnowledgeGraphBuilder()
    builder.add_edge("drug_a", "drug_b", relation_type="INTERACTS_WITH")
    builder.add_edge("drug_b", "condition_c", relation_type="TREATS")

    engine = GraphQueryEngine(builder)

    # Test entity lookup
    entity = engine.get_entity("drug_a")
    assert entity is not None
    assert entity["id"] == "drug_a"

    # Test interactions
    interactions_a = engine.get_interactions("drug_a")
    assert len(interactions_a) == 1
    assert interactions_a[0]["target"] == "drug_b"

    # Test direct pair interaction
    pairs = engine.check_interaction("drug_a", "drug_b")
    assert len(pairs) == 1
    assert pairs[0]["relation"] == "INTERACTS_WITH"

    # Test shortest path
    path = engine.find_shortest_path("drug_a", "condition_c")
    assert path == ["drug_a", "drug_b", "condition_c"]


def test_graph_export():
    builder = KnowledgeGraphBuilder()
    builder.add_edge("aspirin", "ibuprofen", relation_type="INTERACTS_WITH")

    with tempfile.TemporaryDirectory() as tmp_dir:
        json_file = Path(tmp_dir) / "graph.json"
        graphml_file = Path(tmp_dir) / "graph.graphml"

        builder.export_json(json_file)
        builder.export_graphml(graphml_file)

        assert json_file.exists()
        assert graphml_file.exists()

        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert "nodes" in data
            assert "edges" in data
            assert len(data["nodes"]) == 2
            assert len(data["edges"]) == 1
