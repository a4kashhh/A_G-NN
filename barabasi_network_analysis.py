import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))

import matplotlib.pyplot as plt
import networkx as nx


def create_barabasi_network(nodes, links_per_new_node, seed):
    """Create a Barabasi-Albert scale-free network."""
    if nodes < 2:
        raise ValueError("nodes must be at least 2")

    if links_per_new_node < 1:
        raise ValueError("links_per_new_node must be at least 1")

    if links_per_new_node >= nodes:
        raise ValueError("links_per_new_node must be smaller than nodes")

    return nx.barabasi_albert_graph(
        n=nodes,
        m=links_per_new_node,
        seed=seed,
    )


def print_network_summary(graph):
    """Print important complex-network properties."""
    degrees = dict(graph.degree())
    average_degree = sum(degrees.values()) / graph.number_of_nodes()
    degree_centrality = nx.degree_centrality(graph)
    betweenness_centrality = nx.betweenness_centrality(graph)
    clustering = nx.average_clustering(graph)
    density = nx.density(graph)

    print("\nBARABASI-ALBERT COMPLEX NETWORK")
    print("-" * 40)
    print(f"Nodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")
    print(f"Average degree: {average_degree:.2f}")
    print(f"Density: {density:.4f}")
    print(f"Average clustering coefficient: {clustering:.4f}")
    print(f"Is connected: {nx.is_connected(graph)}")

    if nx.is_connected(graph):
        print(f"Average shortest path length: {nx.average_shortest_path_length(graph):.4f}")
        print(f"Diameter: {nx.diameter(graph)}")

    print("\nTop 5 hub nodes by degree:")
    top_by_degree = sorted(degrees.items(), key=lambda item: item[1], reverse=True)[:5]
    for node, degree in top_by_degree:
        print(f"Node {node}: degree = {degree}")

    print("\nTop 5 important nodes by degree centrality:")
    top_by_degree_centrality = sorted(
        degree_centrality.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    for node, score in top_by_degree_centrality:
        print(f"Node {node}: centrality = {score:.4f}")

    print("\nTop 5 bridge nodes by betweenness centrality:")
    top_by_betweenness = sorted(
        betweenness_centrality.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    for node, score in top_by_betweenness:
        print(f"Node {node}: betweenness = {score:.4f}")


def draw_network(graph, output_path, seed):
    """Draw and save the network visualization."""
    degrees = dict(graph.degree())
    max_degree = max(degrees.values())

    node_sizes = [
        250 + 1200 * (degrees[node] / max_degree)
        for node in graph.nodes()
    ]

    node_colors = [
        degrees[node]
        for node in graph.nodes()
    ]

    layout = nx.spring_layout(graph, seed=seed)

    plt.figure(figsize=(11, 8))
    nx.draw_networkx_edges(
        graph,
        layout,
        alpha=0.25,
        edge_color="gray",
    )
    nodes = nx.draw_networkx_nodes(
        graph,
        layout,
        node_size=node_sizes,
        node_color=node_colors,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.7,
    )
    nx.draw_networkx_labels(
        graph,
        layout,
        font_size=8,
        font_color="white",
    )

    plt.colorbar(nodes, label="Node degree")
    plt.title("Barabasi-Albert Scale-Free Network")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Create and analyze a Barabasi-Albert scale-free network."
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=50,
        help="Number of nodes in the network.",
    )
    parser.add_argument(
        "--links",
        type=int,
        default=2,
        help="Number of links each new node creates.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for reproducible results.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("barabasi_network.png"),
        help="Image file where the network graph will be saved.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    graph = create_barabasi_network(
        nodes=args.nodes,
        links_per_new_node=args.links,
        seed=args.seed,
    )

    print_network_summary(graph)
    draw_network(graph, output_path=args.output, seed=args.seed)

    print(f"\nNetwork image saved to: {args.output}")


if __name__ == "__main__":
    main()
