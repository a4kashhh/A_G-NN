#!/usr/bin/env python3
"""Analyze and visualize complex networks.

Examples:
    python3 complex_network_analysis.py --model scale-free --nodes 300
    python3 complex_network_analysis.py --edge-list edges.csv --weighted
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))

import matplotlib.pyplot as plt
import networkx as nx


def build_generated_graph(model: str, nodes: int, seed: int) -> nx.Graph:
    """Create a standard complex-network benchmark graph."""
    if model == "scale-free":
        return nx.barabasi_albert_graph(nodes, m=max(1, min(3, nodes - 1)), seed=seed)
    if model == "small-world":
        return nx.watts_strogatz_graph(nodes, k=min(6, nodes - 1), p=0.15, seed=seed)
    if model == "random":
        return nx.erdos_renyi_graph(nodes, p=min(0.05, 10 / max(nodes, 1)), seed=seed)

    raise ValueError(f"Unknown model: {model}")


def build_ann_graph(layers: list[int]) -> nx.DiGraph:
    """Create a fully connected Artificial Neural Network architecture graph."""
    graph = nx.DiGraph()
    node_idx = 0
    layer_nodes = []
    
    for layer_idx, num_nodes in enumerate(layers):
        current_layer = []
        for _ in range(num_nodes):
            graph.add_node(node_idx, layer=layer_idx)
            current_layer.append(node_idx)
            node_idx += 1
        layer_nodes.append(current_layer)
        
    for i in range(len(layer_nodes) - 1):
        for u in layer_nodes[i]:
            for v in layer_nodes[i+1]:
                graph.add_edge(u, v)
                
    return graph


def build_gnn_graph(nodes: int, seed: int) -> nx.Graph:
    """Create a simple Graph Neural Network neighborhood graph."""
    return nx.connected_caveman_graph(max(1, nodes // 5), 5)


def load_edge_list(path: Path, weighted: bool) -> nx.Graph:
    """Load an undirected network from an edge list.

    Accepted formats:
        source,target
        source target
        source,target,weight
        source target weight
    """
    graph = nx.Graph()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = [part.strip() for part in line.replace(",", " ").split()]
            if len(parts) < 2:
                raise ValueError(f"Line {line_number} has fewer than two columns: {raw_line!r}")

            source, target = parts[0], parts[1]
            if weighted and len(parts) >= 3:
                graph.add_edge(source, target, weight=float(parts[2]))
            else:
                graph.add_edge(source, target)

    return graph


def summarize_graph(graph: nx.Graph) -> dict[str, Any]:
    """Compute core network metrics used in complex-network analysis."""
    component_sizes = sorted(
        (len(component) for component in nx.connected_components(graph)),
        reverse=True,
    )
    largest_component = graph.subgraph(max(nx.connected_components(graph), key=len)).copy()

    summary: dict[str, Any] = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "density": nx.density(graph),
        "average_degree": sum(dict(graph.degree()).values()) / max(graph.number_of_nodes(), 1),
        "average_clustering": nx.average_clustering(graph),
        "number_of_components": nx.number_connected_components(graph),
        "component_sizes": component_sizes,
        "largest_component_nodes": largest_component.number_of_nodes(),
        "largest_component_edges": largest_component.number_of_edges(),
    }

    if largest_component.number_of_nodes() > 1:
        summary["largest_component_average_shortest_path"] = nx.average_shortest_path_length(
            largest_component
        )
        summary["largest_component_diameter"] = nx.diameter(largest_component)

    communities = nx.community.greedy_modularity_communities(graph)
    summary["communities"] = len(communities)
    summary["modularity"] = nx.community.modularity(graph, communities)

    return summary


def get_local_bridges(graph: nx.Graph) -> list[tuple[Any, Any, float]]:
    """Return local bridges and their spans."""
    try:
        bridges = list(nx.local_bridges(graph, with_span=True))
        return sorted(bridges, key=lambda x: x[2] if len(x) > 2 else 0, reverse=True)
    except Exception:
        return []


def top_nodes(graph: nx.Graph, limit: int = 10) -> dict[str, list[tuple[Any, float]]]:
    """Return top nodes by degree, betweenness, closeness, and eigenvector centrality."""
    centralities = {
        "degree": nx.degree_centrality(graph),
        "betweenness": nx.betweenness_centrality(graph),
        "closeness": nx.closeness_centrality(graph),
    }

    try:
        centralities["eigenvector"] = nx.eigenvector_centrality(graph, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        centralities["eigenvector"] = {}

    return {
        name: sorted(values.items(), key=lambda item: item[1], reverse=True)[:limit]
        for name, values in centralities.items()
    }


def plot_network(graph: nx.Graph, output: Path, seed: int) -> None:
    """Save a network visualization colored by community."""
    communities = list(nx.community.greedy_modularity_communities(graph))
    node_to_community = {
        node: community_index
        for community_index, community in enumerate(communities)
        for node in community
    }

    degrees = dict(graph.degree())
    node_sizes = [60 + 10 * degrees[node] for node in graph.nodes()]
    node_colors = [node_to_community[node] for node in graph.nodes()]
    pos = nx.spring_layout(graph, seed=seed, k=None)

    plt.figure(figsize=(12, 9))
    nx.draw_networkx_edges(graph, pos, alpha=0.18, width=0.8)
    nx.draw_networkx_nodes(
        graph,
        pos,
        node_size=node_sizes,
        node_color=node_colors,
        cmap="tab20",
        alpha=0.9,
        linewidths=0.4,
        edgecolors="white",
    )
    plt.title("Complex Network Visualization")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def save_json(data: Any, output: Path) -> None:
    output.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a complex network graph.")
    parser.add_argument("--edge-list", type=Path, help="Path to an edge-list file.")
    parser.add_argument(
        "--model",
        choices=["scale-free", "small-world", "random"],
        default="scale-free",
        help="Generated network model to use when --edge-list is not provided.",
    )
    parser.add_argument("--nodes", type=int, default=300, help="Number of generated nodes.")
    parser.add_argument("--weighted", action="store_true", help="Read a third edge-list column as weight.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--plot", type=Path, default=Path("network_plot.png"), help="Plot output path.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("network_summary.json"),
        help="Summary JSON output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.edge_list:
        graph = load_edge_list(args.edge_list, weighted=args.weighted)
    else:
        graph = build_generated_graph(args.model, nodes=args.nodes, seed=args.seed)

    if graph.number_of_nodes() == 0:
        raise ValueError("The graph has no nodes. Check your edge-list file.")

    summary = summarize_graph(graph)
    rankings = top_nodes(graph)
    result = {"summary": summary, "top_nodes": rankings}

    save_json(result, args.summary)
    plot_network(graph, args.plot, seed=args.seed)

    print(json.dumps(result["summary"], indent=2))
    print(f"\nSaved summary to: {args.summary}")
    print(f"Saved plot to: {args.plot}")


if __name__ == "__main__":
    main()
