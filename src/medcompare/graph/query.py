from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import networkx as nx

from .builder import KnowledgeGraphBuilder

logger = logging.getLogger(__name__)


class GraphQueryEngine:
    """Query engine for exploring entity interactions and paths in the Knowledge Graph."""

    def __init__(self, graph_builder_or_nx_graph: KnowledgeGraphBuilder | nx.MultiDiGraph):
        if isinstance(graph_builder_or_nx_graph, KnowledgeGraphBuilder):
            self.graph = graph_builder_or_nx_graph.graph
        else:
            self.graph = graph_builder_or_nx_graph

    def get_entity(self, entity_name: str) -> Optional[Dict[str, Any]]:
        norm_name = entity_name.strip().lower()
        if self.graph.has_node(norm_name):
            return {"id": norm_name, **self.graph.nodes[norm_name]}
        return None

    def get_interactions(self, entity_name: str) -> List[Dict[str, Any]]:
        """Get all incoming and outgoing relations for a given entity."""
        norm_name = entity_name.strip().lower()
        if not self.graph.has_node(norm_name):
            return []

        results = []

        # Outgoing edges
        for _, target, key, attrs in self.graph.out_edges(norm_name, data=True, keys=True):
            target_node = self.graph.nodes[target]
            results.append({
                "direction": "outgoing",
                "source": norm_name,
                "target": target,
                "target_label": target_node.get("label", target),
                "target_type": target_node.get("type", "entity"),
                "relation": attrs.get("relation", key),
                "metadata": attrs
            })

        # Incoming edges
        for source, _, key, attrs in self.graph.in_edges(norm_name, data=True, keys=True):
            source_node = self.graph.nodes[source]
            results.append({
                "direction": "incoming",
                "source": source,
                "source_label": source_node.get("label", source),
                "source_type": source_node.get("type", "entity"),
                "target": norm_name,
                "relation": attrs.get("relation", key),
                "metadata": attrs
            })

        return results

    def check_interaction(self, drug_a: str, drug_b: str) -> List[Dict[str, Any]]:
        """Check for direct relations between drug_a and drug_b in either direction."""
        a_id = drug_a.strip().lower()
        b_id = drug_b.strip().lower()

        if not self.graph.has_node(a_id) or not self.graph.has_node(b_id):
            return []

        matches = []

        # A -> B
        if self.graph.has_edge(a_id, b_id):
            edge_dict = self.graph.get_edge_data(a_id, b_id)
            for k, attrs in edge_dict.items():
                matches.append({
                    "source": a_id,
                    "target": b_id,
                    "relation": attrs.get("relation", k),
                    "metadata": attrs
                })

        # B -> A
        if self.graph.has_edge(b_id, a_id):
            edge_dict = self.graph.get_edge_data(b_id, a_id)
            for k, attrs in edge_dict.items():
                matches.append({
                    "source": b_id,
                    "target": a_id,
                    "relation": attrs.get("relation", k),
                    "metadata": attrs
                })

        return matches

    def find_shortest_path(self, source: str, target: str) -> Optional[List[str]]:
        """Find the shortest undirected path between source and target entities."""
        s_id = source.strip().lower()
        t_id = target.strip().lower()

        if not self.graph.has_node(s_id) or not self.graph.has_node(t_id):
            return None

        # Convert to undirected view for pathfinding
        undirected_g = self.graph.to_undirected()
        try:
            path = nx.shortest_path(undirected_g, source=s_id, target=t_id)
            return path
        except nx.NetworkXNoPath:
            return None
