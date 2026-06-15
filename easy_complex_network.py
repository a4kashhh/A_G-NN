import matplotlib.pyplot as plt
import networkx as nx


# Create a simple complex network using the Barabasi-Albert model.
# This model creates a scale-free network, where some nodes become hubs.
nodes = 30
edges_per_new_node = 2
graph = nx.barabasi_albert_graph(nodes, edges_per_new_node)


# Calculate basic network measures.
print("Number of nodes:", graph.number_of_nodes())
print("Number of edges:", graph.number_of_edges())
print("Network density:", nx.density(graph))
print("Average clustering coefficient:", nx.average_clustering(graph))


# Find the most important nodes using degree centrality.
degree_centrality = nx.degree_centrality(graph)
top_nodes = sorted(degree_centrality.items(), key=lambda item: item[1], reverse=True)[:5]

print("\nTop 5 important nodes:")
for node, score in top_nodes:
    print("Node", node, "score:", round(score, 3))


# Draw the network.
position = nx.spring_layout(graph)
nx.draw(
    graph,
    position,
    with_labels=True,
    node_color="skyblue",
    node_size=700,
    edge_color="gray",
)

plt.title("Simple Complex Network")
plt.show()
