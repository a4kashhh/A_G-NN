import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
from pyvis.network import Network
import tempfile
import os

from complex_network_analysis import (
    build_generated_graph,
    summarize_graph,
    top_nodes,
    get_local_bridges,
    build_ann_graph,
    build_gnn_graph
)

# Configuration for aesthetics
st.set_page_config(page_title="Complex Network Explorer", layout="wide", page_icon="🌐")

st.markdown("""
<style>
    .main { background-color: #0E1117; color: white; font-family: 'Inter', sans-serif; }
    h1, h2, h3 { color: #4FC3F7; font-weight: 600; }
    .stButton>button { border-radius: 8px; background: linear-gradient(135deg, #4FC3F7, #0288D1); color: white; font-weight: bold; border: none; }
    .stSelectbox>div>div { border-radius: 8px; }
    .metric-card { background-color: #1E2127; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); text-align: center; }
    .metric-value { font-size: 2em; font-weight: bold; color: #4FC3F7; }
</style>
""", unsafe_allow_html=True)

st.title("🌐 Complex Network Explorer")
st.markdown("Explore, generate, and analyze complex networks and neural architectures with interactive visualizations.")

def display_pyvis(graph, height="500px"):
    net = Network(height=height, width="100%", bgcolor="#1E2127", font_color="white", notebook=False)
    net.from_nx(graph)
    # Adding some physics for better visual layout
    net.barnes_hut()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
        net.save_graph(tmp.name)
        with open(tmp.name, 'r', encoding='utf-8') as f:
            html_data = f.read()
    st.components.v1.html(html_data, height=int(height.replace("px", "")) + 20)
    os.unlink(tmp.name)

tab1, tab2, tab3 = st.tabs(["📊 Network Analysis", "🧠 GNN/ANN Visualizer", "✏️ Custom Network Builder"])

with tab1:
    st.header("Network Properties & Analysis")
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("Configuration")
        model_type = st.selectbox("Select Model", ["scale-free", "small-world", "random"])
        num_nodes = st.slider("Number of Nodes", min_value=10, max_value=500, value=100)
        seed = st.number_input("Random Seed", value=42)
        generate_btn = st.button("Generate Network")
        
    if generate_btn or 'network_graph' not in st.session_state:
        st.session_state.network_graph = build_generated_graph(model_type, num_nodes, seed)
    
    graph = st.session_state.network_graph
    
    with col2:
        display_pyvis(graph, height="600px")
        
    st.subheader("Network Metrics")
    summary = summarize_graph(graph)
    
    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    with mcol1:
        st.markdown(f"<div class='metric-card'>Nodes<br><span class='metric-value'>{summary['nodes']}</span></div>", unsafe_allow_html=True)
    with mcol2:
        st.markdown(f"<div class='metric-card'>Edges<br><span class='metric-value'>{summary['edges']}</span></div>", unsafe_allow_html=True)
    with mcol3:
        st.markdown(f"<div class='metric-card'>Avg Degree<br><span class='metric-value'>{summary['average_degree']:.2f}</span></div>", unsafe_allow_html=True)
    with mcol4:
        st.markdown(f"<div class='metric-card'>Density<br><span class='metric-value'>{summary['density']:.4f}</span></div>", unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_bridge, col_cent = st.columns(2)
    with col_bridge:
        st.subheader("🌉 Local Bridges")
        bridges = get_local_bridges(graph)
        if bridges:
            st.dataframe([{"Source": u, "Target": v, "Span": span} for u, v, span in bridges[:10]], use_container_width=True)
        else:
            st.info("No local bridges found.")
            
    with col_cent:
        st.subheader("🎯 Top Nodes by Betweenness")
        rankings = top_nodes(graph)
        st.dataframe([{"Node": node, "Betweenness Centrality": val} for node, val in rankings["betweenness"][:10]], use_container_width=True)

with tab2:
    st.header("Neural Network Architectures")
    net_type = st.radio("Select Network Type", ["Artificial Neural Network (ANN)", "Graph Neural Network (GNN)"], horizontal=True)
    
    if "ANN" in net_type:
        st.subheader("ANN Topology")
        layers_input = st.text_input("Layer Sizes (comma separated)", "4, 8, 4, 2")
        try:
            layers = [int(x.strip()) for x in layers_input.split(",")]
            ann_graph = build_ann_graph(layers)
            
            # Positioning for pyvis doesn't inherently follow layers, so we use matplotlib for structured layer view
            pos = nx.multipartite_layout(ann_graph, subset_key="layer")
            fig, ax = plt.subplots(figsize=(10, 6))
            fig.patch.set_facecolor('#1E2127')
            ax.set_facecolor('#1E2127')
            nx.draw(ann_graph, pos, ax=ax, node_color='#4FC3F7', node_size=300, edge_color='gray', with_labels=False)
            st.pyplot(fig)
        except ValueError:
            st.error("Please enter valid integers separated by commas.")
            
    else:
        st.subheader("GNN Neighborhood Graph")
        gnn_nodes = st.slider("Nodes in Graph", min_value=10, max_value=200, value=50)
        gnn_graph = build_gnn_graph(gnn_nodes, seed=42)
        display_pyvis(gnn_graph, height="500px")

with tab3:
    st.header("Custom Network Builder")
    st.markdown("Add edges to build your custom network. Format: `NodeA, NodeB`")
    
    if 'custom_edges' not in st.session_state:
        st.session_state.custom_edges = []
        
    ccol1, ccol2 = st.columns([1, 2])
    with ccol1:
        new_edge = st.text_input("New Edge (e.g., A, B)")
        if st.button("Add Edge"):
            parts = [p.strip() for p in new_edge.split(",")]
            if len(parts) == 2:
                st.session_state.custom_edges.append((parts[0], parts[1]))
            else:
                st.warning("Please format as 'Source, Target'")
                
        if st.button("Clear Custom Network"):
            st.session_state.custom_edges = []
            
        st.subheader("Edge List")
        for e in st.session_state.custom_edges:
            st.write(f"{e[0]} ↔️ {e[1]}")
            
    with ccol2:
        if st.session_state.custom_edges:
            custom_graph = nx.Graph()
            custom_graph.add_edges_from(st.session_state.custom_edges)
            display_pyvis(custom_graph, height="500px")
            
            summary_custom = summarize_graph(custom_graph)
            st.write("### Network Properties")
            st.json(summary_custom)
        else:
            st.info("Add some edges to visualize the network.")
