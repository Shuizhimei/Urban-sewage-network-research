import pickle
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import numpy as np
import os
import csv
import argparse
from scipy.stats import wasserstein_distance
from collections import Counter

# Part Dimension - Component, Rate of largest component 
def count_connected_components_and_plot(directed_graph, region):
    
    undirected_graph = directed_graph.to_undirected()
    components = list(nx.connected_components(undirected_graph))
    
    # Number of connected components
    num_components = len(components)

    # Calculate the size of components
    component_sizes = [len(component) for component in components]

    # The size of the largest component
    largest_size = max(component_sizes) if component_sizes else 0
    ratio_size = largest_size/directed_graph.number_of_nodes()

    # Obtain the frequency of all components
    size_counts = {}
    for size in component_sizes:
        size_counts[size] = size_counts.get(size, 0) + 1

    plt.figure(figsize=(8, 6))
    plt.hist(component_sizes, bins=range(1, max(component_sizes) + 2), edgecolor='black', alpha=0.7)
    plt.title('Distribution of Component Sizes-'+region+' (Biggest:'+str(largest_size)+')')
    plt.xlabel('Component Size')
    plt.ylabel('Frequency')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig('Data_overview/'+region+'/component.pdf', format='pdf')

    return num_components, ratio_size

# Part Dimension - Nodes, Edges; Part Connectivity - Density 
def node_edge_density(G):
    number_of_nodes = G.number_of_nodes()  
    number_of_edges = G.number_of_edges()  

    density = nx.density(G)

    return number_of_nodes, number_of_edges, density

# Part Dimension - Diameter of largest component
def diameter_largecomp(G):
    # Find the largest connected component
    largest_cc = max(nx.weakly_connected_components(G), key=len)

    # Create a subgraph for the largest connected component
    largest_cc_subgraph = G.subgraph(largest_cc).to_undirected()

    # Calculate the diameter
    if len(largest_cc_subgraph) > 1:
        diameter = nx.diameter(largest_cc_subgraph)
    else:
        diameter = 0  # If there's only one node, the diameter is 0

    return diameter

# Part Attribute correlation - Assortativity
def assortativity(G):
    degree_assortativity = nx.degree_assortativity_coefficient(G)
    return degree_assortativity

# Part Efficiency - Average global efficiency
def average_global_efficiency(graph):
    # Get the shortest path lengths
    lengths = dict(nx.all_pairs_shortest_path_length(graph))
    
    # Calculate efficiency for each pair of nodes
    efficiencies = []
    for u in lengths:
        for v in lengths[u]:
            if u != v and lengths[u][v] > 0:
                efficiencies.append(1 / lengths[u][v])
    
    # Return the average efficiency
    return np.mean(efficiencies) if efficiencies else 0

# Part Efficiency - Average shortest path
def average_shortest_path_length(graph):
    lengths = []
    for component in nx.weakly_connected_components(graph):
        subgraph = graph.subgraph(component).copy()
        sp_lengths = []
        for source, target_lengths in nx.all_pairs_shortest_path_length(subgraph):
            sp_lengths.extend(target_lengths.values())
        if sp_lengths:  # 确保子图有路径
            lengths.append(np.mean(sp_lengths))
    return np.mean(lengths) if lengths else 0

# Part Centrality - Central point dominance
def calculate_network_centralization(graph, type):
    """
    Network Centralization

    Parameters:
    - graph: networkx.Graph or networkx.DiGraph
    - type: centralization indicator

    Returns:
    - centralization: Value of centralization
    """

    n = graph.number_of_nodes() 


    if type == "degree":
        centrality_values = nx.degree_centrality(graph).values()
        denominator = n - 2 if n > 3 else 1 
    elif type == "betweeness":
        centrality_values = nx.betweenness_centrality(graph).values()
        denominator = n - 1 if n > 2 else 1 
    elif type == "closeness":
        centrality_values = nx.closeness_centrality(graph).values()
        denominator = (n - 1)*(n - 2)/(2 * n - 3) if n > 2 else 1 

    max_centrality = max(centrality_values)
    numerator = sum(max_centrality - c for c in centrality_values)

    centralization = numerator / denominator
    return centralization

def normalized_harmonic_centrality(G):
    """
    Normalized Harmonic Centrality
    
    Parameters：
    G: networkx.Graph or networkx.DiGraph
    
    Returns：
    dict - Normalized Harmonic Centrality of All Nodes
    """

    harmonic_centrality = nx.harmonic_centrality(G)
    N = len(G)
    normalized_centrality = {node: value / (N - 1) if N > 1 else 0
                             for node, value in harmonic_centrality.items()}
    return normalized_centrality

# Part Diversity - Heterogeneity
def calculate_heterogeneity(graph):
    degrees = [deg for _, deg in graph.degree()]
    
    if len(degrees) == 0:
        return 0
    
    mean_degree = np.mean(degrees)
    std_degree = np.std(degrees)
    
    heterogeneity = std_degree / mean_degree if mean_degree > 0 else 0
    return heterogeneity

# Part Hierarchy
def compute_horton_stream_hierarchy(graph):
    """
    Compute the intrinsic relevance of nodes in a directed graph using Horton’s stream hierarchy.

    Parameters:
    graph (networkx.DiGraph): A directed graph representing the network.

    Returns:
    dict: A dictionary where keys are nodes and values are their computed Horton relevance.
    """
    if not isinstance(graph, nx.DiGraph):
        raise TypeError("Input graph must be a directed graph (networkx.DiGraph).")
    
    # Initialize all nodes with relevance of 1
    relevance = {node: 1 for node in graph.nodes}
    
    # Perform a topological sort of the graph to process nodes from sources to sinks
    try:
        topo_order = list(nx.topological_sort(graph))
    except nx.NetworkXUnfeasible:
        raise ValueError("The graph contains cycles. Horton’s hierarchy requires an acyclic graph.")
    
    # Traverse nodes in reverse topological order (from sinks to sources)
    for node in topo_order:
        predecessors = list(graph.predecessors(node))
        
        if len(predecessors) == 0:
            # Leaf nodes (pipes without affluent) retain relevance of 1
            continue
        
        # Determine the relevance of the current node based on successors
        predecessor_relevance = [relevance[prede] for prede in predecessors]
        if predecessor_relevance.count(max(predecessor_relevance)) == 1:
            relevance[node] = max(predecessor_relevance)
        elif predecessor_relevance.count(max(predecessor_relevance)) > 1:
            relevance[node] = max(predecessor_relevance) + 1
        else:
            raise ValueError("bug")
    return relevance

def compute_main_branch_contribution(relevance, threshold):
    """
    Contribution of main branch in the network
    Parameters:
    - relevance (dict): {node: relevance}.
    - threshold (int): Threshold for the main branch
    
    Returns:
    - float: Main branch contribution.
    """
    total_relevance = sum(relevance.values())
    main_branch_relevance = sum(r for r in relevance.values() if r >= threshold)
    return main_branch_relevance / total_relevance

def relevance_count(node_relevance):
    """
    Count the number of nodes corresponding to each relevance value.
    
    Parameters：
    node_relevance(dict): {node: relevance}.
    
    Returns：
    dict - {value of relevance: number of nodes with given value}
    """
    relevance_dict = {}
    for node, relevance in node_relevance.items():
        if relevance in relevance_dict:
            relevance_dict[relevance] += 1
        else:
            relevance_dict[relevance] = 1
    return relevance_dict

def plot_pdf_relevance(confluence_stats, region):
    """
    PDF of relavance visualization

    Parameters:
    - confluence_stats(dict): {value of relevance: number of nodes with given value}
    - region(str): Name of region
    """
    
    x = np.array(list(confluence_stats.keys())) 
    y = np.array(list(confluence_stats.values())) 

    total_count = y.sum()  
    pdf = y / total_count 

    plt.figure(figsize=(10, 7))
    plt.bar(x, pdf, color="skyblue", width=0.4, align="center")

    plt.xlabel("Relevance", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.title("Relevance PDF-"+region, fontsize=14)
    plt.xticks(sorted(set(x))) 
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig('Data_overview/'+region+'/relevance.pdf', format='pdf')

# Part Weighted Centrality - embedding the intrinsic relevance of nodes and directions for pipes
def weighted_degree_centrality(graph, relevance):
    """
    Weighted degree centrality calculation with consideration of relavance
    
    Parameters：
    - graph: networkx 
    - relevance: {node: relevance}.
    
    Returns：
    - weighted_centrality: {node: weighted degree centrality}
    """

    weighted_centrality = {}
    
    for node in graph.nodes:

        neighbors = graph.neighbors(node)
        centrality = sum(relevance.get(neighbor, 0) for neighbor in neighbors)
        weighted_centrality[node] = centrality / (len(graph.nodes)-1)
    
    return weighted_centrality

def weighted_harmonic_centrality(graph, relevance):
    """
    Weighted Harmonic Centrality-normalized version
    
    Parameters：
    - graph: networkx 
    - relevance: {node: relevance}.
    
    Returns：
    - harmonic_centrality: {node: weighted harmonic centrality}
    """

    harmonic_centrality = {node: 0 for node in graph.nodes}
    
    shortest_paths = dict(nx.shortest_path_length(graph, weight='weight'))
    
    for v in graph.nodes:
        for u in graph.nodes:
            if u != v:
                distance = shortest_paths.get(v, {}).get(u, float('inf'))
                if distance != float('inf') and relevance.get(u, 0) > 0:
                    harmonic_centrality[v] += relevance[u] / distance
    
    normalized_harmonic_centrality = {node: centrality / (len(graph.nodes) - 1) 
                                      for node, centrality in harmonic_centrality.items()}
    
    return normalized_harmonic_centrality

def weighted_betweenness_centrality(graph, relevance):
    """
    Weighted Betweenness Centrality
    
    Parameters：
    - graph: networkx 
    - relevance:  {node: relevance}.
    - normalized: True/False
    
    Return：
    - betweenness_centrality: {node: weighted betweenness centrality}
    """

    betweenness_centrality = {node: 0 for node in graph.nodes}
    
    for source in graph.nodes:
        shortest_paths_length = nx.single_source_dijkstra_path_length(graph, source, weight='weight')
        shortest_paths = nx.single_source_dijkstra_path(graph, source, weight='weight')
        
        for target in graph.nodes:
            if source == target:
                continue
        
            if target not in shortest_paths:
                continue
            path = shortest_paths[target]

            for i, node in enumerate(path[1:-1]): 
                betweenness_centrality[node] += (
                    relevance[source] * relevance[target] / len(path)
                )

    scale = (len(graph.nodes) - 1) * (len(graph.nodes) - 2) 
    for node in betweenness_centrality:
        betweenness_centrality[node] /= scale
    
    return betweenness_centrality

# Difference between real network and binary tree
def count_confluence_pipes(graph):
    """
    Statistics on the distribution of various convergence points (number of pipeline convergences) in the network
    Parameters:
    - graph (nx.DiGraph)
    
    Returns:
    - confluence_stats (dict): {number of pipeline convergences: number of nodes}
    """
    confluence_nodes = {node: graph.in_degree(node) for node in graph.nodes if graph.in_degree(node) >= 1}
    
    confluence_stats = Counter(confluence_nodes.values())
    
    return dict(confluence_stats)

def plot_confluence_pdf(confluence_stats, region):
    """
    PDF of pipeline convergences visualization

    Parameters:
    - confluence_stats (dict): {number of pipeline convergences: number of nodes}
    """

    x = np.array(list(confluence_stats.keys())) 
    y = np.array(list(confluence_stats.values())) 
    
    total_count = y.sum() 
    pdf = y / total_count 

    plt.figure(figsize=(8, 6))
    plt.bar(x, pdf, color="skyblue", width=0.6)
    plt.xlabel("Confluence", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.title("Confluence PDF-"+region, fontsize=14)
    plt.xticks(x)  
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.savefig('Data_overview/'+region+'/confluence.pdf', format='pdf')

# For relavance count
def generate_binary_tree(num_nodes):
    """
    Generate a standard binary tree as a directed graph with edges directed from leaves to parents.

    Parameters:
        num_nodes (int): The number of nodes in the binary tree.

    Returns:
        nx.DiGraph: A directed graph representing the binary tree.
    """
    if num_nodes <= 0:
        raise ValueError("Number of nodes must be greater than 0.")

    tree = nx.DiGraph()

    for i in range(num_nodes):
        left_child = 2 * i + 1
        right_child = 2 * i + 2

        if left_child < num_nodes:
            tree.add_edge(left_child, i)
        if right_child < num_nodes:
            tree.add_edge(right_child, i)

    return tree

# For confluence count
def create_binary_tree(num_nodes):
    """
    Create standard binary tree network
    Parameters:
    - num_nodes (int): Number of nodes
    
    Returns:
    - tree (nx.DiGraph): Digraph of binary tree
    """
    # Height of binary tree h
    height = 0
    while (2 ** (height + 1) - 1) < num_nodes:
        height += 1
    
    tree = nx.balanced_tree(r=2, h=height, create_using=nx.DiGraph())
    
    # remove excess nodes
    if len(tree.nodes) > num_nodes:
        excess_nodes = list(tree.nodes)[num_nodes:]
        tree.remove_nodes_from(excess_nodes)
    
    return tree

def count_non_leaf_nodes_and_confluence_stats(tree):
    """
    Count the number of non-leaf nodes and generate a dictionary of aggregation pipeline counts
    
    Parameters:
    - tree (nx.DiGraph)
    
    Returns:
    - non_leaf_count (int): Number of non-leaf nodes
    - confluence_stats (dict): {out degree: number of nodes}
    """
    confluence_stats = {}

    for node in tree.nodes:
        out_degree = tree.out_degree(node) 
        if out_degree > 0: 
            if out_degree not in confluence_stats:
                confluence_stats[out_degree] = 0
            confluence_stats[out_degree] += 1
    
    return confluence_stats

if __name__=='__main__': 

    parser = argparse.ArgumentParser(usage="it's usage tip.", description="Analyze one network")

    # add params
    parser.add_argument("--outfile",type=str,default="Result/network_indicators_5.csv",help="File stored results") 
    parser.add_argument("--region",type=str,default="TM",help="The region of the data")

    args = parser.parse_args() 

    output_file=args.outfile
    region=args.region

    graph_file = 'DATA/real_life_case_network/'+region+'_prepared/pipe_'+region+'_clean_relabel.pkl'
    graph_data = open(graph_file,'rb')
    graph = pickle.load(graph_data)

    print(f"Dimension part analysis")
    num_components, ratio_size = count_connected_components_and_plot(graph, region)
    number_of_nodes, number_of_edges, density = node_edge_density(graph)
    diameter = diameter_largecomp(graph)

    print(f"Attribute correlation part analysis")
    degree_assortativity = assortativity(graph)

    print(f"Efficiency part analysis")
    efficiency = average_global_efficiency(graph)
    avg_path_length = average_shortest_path_length(graph)

    print(f"Centralization part analysis")
    dgree_centralization = calculate_network_centralization(graph, 'degree')
    betweenness_centralization = calculate_network_centralization(graph, 'betweeness')
    closeness_centralization = calculate_network_centralization(graph, 'closeness')
    
    print(f"Diversity part analysis")
    heterogeneity = calculate_heterogeneity(graph)

    print(f"Hierachy part analysis")
    relevance = compute_horton_stream_hierarchy(graph)
    threshold = 5
    main_contribution = compute_main_branch_contribution(relevance, threshold)
    graph_relevance_count = relevance_count(relevance)
    plot_pdf_relevance(graph_relevance_count, region)

    print("Relevance difference analysis")
    tree_graph = generate_binary_tree(graph.number_of_nodes())
    tree_relevance = compute_horton_stream_hierarchy(tree_graph)
    tree_relevance_count = relevance_count(tree_relevance)

    real_conf_rel = np.array(list(graph_relevance_count.keys()))  
    real_count_rel = np.array(list(graph_relevance_count.values()))
    tree_conf_rel = np.array(list(tree_relevance_count.keys()))  
    tree_count_rel = np.array(list(tree_relevance_count.values()))

    relevance_difference = wasserstein_distance(real_conf_rel,tree_conf_rel,real_count_rel,tree_count_rel)

    print("Confluence analysis")
    confluence_stats = count_confluence_pipes(graph)
    plot_confluence_pdf(confluence_stats, region)
    
    print("Confluence difference analysis")
    binary_tree = create_binary_tree(graph.number_of_nodes())
    tree_stats = count_non_leaf_nodes_and_confluence_stats(binary_tree)

    real_conf_array = np.array(list(confluence_stats.keys()))  
    real_count_array = np.array(list(confluence_stats.values()))
    tree_conf_array = np.array(list(tree_stats.keys()))  
    tree_count_array = np.array(list(tree_stats.values()))

    confluence_difference = wasserstein_distance(real_conf_array,tree_conf_array,real_count_array,tree_count_array)

    # Prepare data for saving
    row = [
        region, number_of_nodes, number_of_edges, num_components, ratio_size, density, diameter, efficiency, avg_path_length, degree_assortativity,
        dgree_centralization, betweenness_centralization, closeness_centralization, main_contribution, heterogeneity,
        relevance_difference, confluence_difference
    ]

    # Check if the file exists
    file_exists = os.path.isfile(output_file)

    # Column names
    column_names = [
        'region', 'number_of_nodes', 'number_of_edges', 'number_of_component', 'rate_of_largest_component', 'density', 'diameter', 'efficiency',
        'average_path_length', 'assortativity', 'degree_centralization', 'betweenness_centralization',
        'closeness_centralization', 'main_contribution', 'heterogeneity', 'relevance_difference',
        'confluence_difference'
    ]

    # Write data to CSV
    with open(output_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(column_names)  # Write header if the file does not exist
        writer.writerow(row)  # Append the row