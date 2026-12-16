from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import networkx as nx

logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder:
    """Builds and manages a NetworkX MultiDiGraph representing drug entities and interactions."""

    def __init__(self):
        self.graph = nx.MultiDiGraph()

    def add_node(self, node_id: str, label: str, node_type: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add or update an entity node in the graph."""
        norm_id = node_id.strip().lower()
        node_meta = {
            "label": label,
            "type": node_type,
            **(metadata or {})
        }
        if self.graph.has_node(norm_id):
            self.graph.nodes[norm_id].update(node_meta)
        else:
            self.graph.add_node(norm_id, **node_meta)

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add a directed relational edge between source and target nodes."""
        s_id = source_id.strip().lower()
        t_id = target_id.strip().lower()

        # Ensure nodes exist
        if not self.graph.has_node(s_id):
            self.add_node(s_id, label=source_id, node_type="entity")
        if not self.graph.has_node(t_id):
            self.add_node(t_id, label=target_id, node_type="entity")

        edge_meta = {
            "relation": relation_type,
            **(metadata or {})
        }
        self.graph.add_edge(s_id, t_id, key=relation_type, **edge_meta)

    def load_from_extracted_relations(self, file_path: Path | str) -> int:
        """Load extracted relation items from JSONL file into the graph."""
        path = Path(file_path)
        if not path.exists():
            logger.error(f"Extracted relations file not found: {path}")
            return 0

        count = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                
                # Extract relation list if record is a chunk container object
                items_to_process = []
                if isinstance(record.get("interactions"), list):
                    for item in record["interactions"]:
                        if isinstance(item, dict):
                            items_to_process.append({
                                "section": record.get("section"),
                                "source_drug": record.get("source_drug"),
                                "chunk_id": record.get("chunk_id"),
                                **item
                            })
                elif isinstance(record.get("relations"), list):
                    for item in record["relations"]:
                        if isinstance(item, dict):
                            items_to_process.append({
                                "section": record.get("section"),
                                "source_drug": record.get("source_drug"),
                                "chunk_id": record.get("chunk_id"),
                                **item
                            })
                else:
                    items_to_process.append(record)

                for item in items_to_process:
                    source = item.get("source_entity", item.get("subject", item.get("source_drug")))
                    target = item.get("target_entity", item.get("object"))
                    relation = item.get("relation_type", item.get("predicate", "INTERACTS_WITH"))
                    source_type = item.get("source_type", item.get("subject_type", "Drug"))
                    target_type = item.get("target_type", item.get("object_type", "Entity"))

                    if source and target:
                        self.add_node(source, label=source, node_type=source_type)
                        self.add_node(target, label=target, node_type=target_type)
                        self.add_edge(
                            source_id=source,
                            target_id=target,
                            relation_type=relation,
                            metadata={
                                "section": item.get("section"),
                                "snippet": item.get("evidence_text", item.get("snippet", item.get("sentence"))),
                                "chunk_id": item.get("chunk_id")
                            }
                        )
                        count += 1

        logger.info(f"Loaded {count} relations into KnowledgeGraphBuilder from {path}")
        return count

    def get_summary_stats(self) -> Dict[str, Any]:
        """Return graph node, edge, and type counts."""
        node_types: Dict[str, int] = {}
        for _, attrs in self.graph.nodes(data=True):
            ntype = attrs.get("type", "unknown")
            node_types[ntype] = node_types.get(ntype, 0) + 1

        edge_types: Dict[str, int] = {}
        for _, _, _, attrs in self.graph.edges(data=True, keys=True):
            rel = attrs.get("relation", "unknown")
            edge_types[rel] = edge_types.get(rel, 0) + 1

        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "node_types": node_types,
            "edge_types": edge_types,
        }

    def export_json(self, output_path: Path | str) -> None:
        """Export graph to node/edge list JSON file."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "nodes": [
                {"id": n, **attrs} for n, attrs in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, "key": k, **attrs}
                for u, v, k, attrs in self.graph.edges(data=True, keys=True)
            ]
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Exported knowledge graph JSON to {out_path}")

    def export_graphml(self, output_path: Path | str) -> None:
        """Export graph to GraphML format."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # GraphML requires simple string/number attributes
        g_copy = nx.MultiDiGraph()
        for n, attrs in self.graph.nodes(data=True):
            clean_attrs = {k: str(v) for k, v in attrs.items()}
            g_copy.add_node(n, **clean_attrs)

        for u, v, k, attrs in self.graph.edges(data=True, keys=True):
            clean_attrs = {k: str(v) for k, v in attrs.items()}
            g_copy.add_edge(u, v, key=str(k), **clean_attrs)

        nx.write_graphml(g_copy, out_path)
        logger.info(f"Exported knowledge graph GraphML to {out_path}")
