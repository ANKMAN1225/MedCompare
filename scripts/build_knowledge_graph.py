import argparse
import json
import logging
from pathlib import Path

from medcompare.config import get_settings
from medcompare.graph.builder import KnowledgeGraphBuilder
from medcompare.graph.query import GraphQueryEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build Phase 5 Knowledge Graph from extracted relations.")
    parser.add_argument(
        "--input",
        default=str(settings.data_dir / "processed" / "us" / "extracted_relations.jsonl"),
        help="Path to input extracted relations JSONL file."
    )
    parser.add_argument(
        "--output-dir",
        default=str(settings.graph_dir),
        help="Directory to save exported graph files (JSON & GraphML)."
    )
    parser.add_argument(
        "--query-drug",
        default=None,
        help="Optional drug name to query after graph construction."
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    logger.info(f"Building Knowledge Graph from {input_path}")
    builder = KnowledgeGraphBuilder()

    if input_path.exists():
        count = builder.load_from_extracted_relations(input_path)
        logger.info(f"Loaded {count} relations.")
    else:
        logger.warning(f"Input file {input_path} does not exist. Using empty graph.")

    stats = builder.get_summary_stats()
    print("\n--- Knowledge Graph Summary ---")
    print(f"Nodes: {stats['num_nodes']}")
    print(f"Edges: {stats['num_edges']}")
    print(f"Node Types: {json.dumps(stats['node_types'], indent=2)}")
    print(f"Edge Types: {json.dumps(stats['edge_types'], indent=2)}")

    json_out = output_dir / "knowledge_graph.json"
    graphml_out = output_dir / "knowledge_graph.graphml"

    builder.export_json(json_out)
    builder.export_graphml(graphml_out)

    if args.query_drug:
        engine = GraphQueryEngine(builder)
        interactions = engine.get_interactions(args.query_drug)
        print(f"\n--- Interactions for {args.query_drug} ({len(interactions)} found) ---")
        for item in interactions:
            print(f"- [{item['direction'].upper()}] {item.get('source', item.get('target'))} "
                  f"--({item['relation']})--> {item.get('target', item.get('source'))}")


if __name__ == "__main__":
    main()
