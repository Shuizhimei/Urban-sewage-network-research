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
    number_of_nodes = G.number_of_nodes()  # 节点数
    number_of_edges = G.number_of_edges()  # 边数

    # 密度 (Density): 图中实际存在的边数与最大可能边数的比值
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
# 小于1是因为比如有很多对节点之间的距离为1，然后除以n(n-1)，就变成小于1了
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
def calculate_network_centralization(centrality):
    """
    计算网络中心性 (Network Centralization)

    参数:
    - graph: networkx.Graph 或 networkx.DiGraph，网络图
    - centrality_values: 节点的中心性字典

    返回:
    - centralization: 网络中心性值
    """
    # 最大中心性值
    centrality_values = centrality.values()
    max_centrality = max(centrality_values)

    # 节点数
    n = len(centrality_values)

    # 计算中心性分子部分
    numerator = sum(max_centrality - c for c in centrality_values)
    
    # 理论最大中心化值
    denominator = n - 1 if n > 2 else 1  

    # 计算网络中心性
    centralization = numerator / denominator
    return centralization

def normalized_harmonic_centrality(G):
    """
    计算归一化的 Harmonic Centrality
    
    参数：
    G: networkx.Graph 或 networkx.DiGraph - 网络
    
    返回：
    dict - 每个节点对应的归一化 Harmonic Centrality
    """
    # 计算原始 Harmonic Centrality
    harmonic_centrality = nx.harmonic_centrality(G)
    # 网络规模
    N = len(G)
    # 归一化
    normalized_centrality = {node: value / (N - 1) if N > 1 else 0
                             for node, value in harmonic_centrality.items()}
    return normalized_centrality

# Part Diversity - Heterogeneity
def calculate_heterogeneity(graph):
    # 获取所有节点的度数
    degrees = [deg for _, deg in graph.degree()]
    
    # 如果网络中没有边，返回0（无异质性）
    if len(degrees) == 0:
        return 0
    
    # 计算平均度数和标准差
    mean_degree = np.mean(degrees)
    std_degree = np.std(degrees)
    
    # 计算异质性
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
    计算主干贡献度
    Parameters:
    - relevance (dict): 节点的内在关联值 {node: relevance}.
    - threshold (int): 定义主干节点的关联值阈值.
    
    Returns:
    - float: 主干贡献度.
    """
    total_relevance = sum(relevance.values())
    main_branch_relevance = sum(r for r in relevance.values() if r >= threshold)
    return main_branch_relevance / total_relevance

def relevance_count(node_relevance):
    """
    统计每个relevance值对应的节点数量。
    
    参数：
    node_relevance: dict - 原始字典，key为节点序号，value为relevance值
    
    返回：
    dict - 新的字典，key为relevance值，value为拥有该值的节点数量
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
    基于网络节点关联程度统计的字典绘制概率密度函数 (PDF) 。
    Parameters:
    - confluence_stats(dict): 区域的 {关联性: 节点数量}
    - region(str): 区域名
    """
    # 数据准备
    x = np.array(list(confluence_stats.keys()))  # 区域的关联性
    y = np.array(list(confluence_stats.values()))  # 区域的节点数量

    # 计算 PDF
    total_count = y.sum()  # 区域总节点数
    pdf = y / total_count  # 概率密度值

    # 绘制 PDF
    plt.figure(figsize=(10, 7))
    plt.bar(x, pdf, color="skyblue", width=0.4, align="center")

    # 图形设置
    plt.xlabel("Relevance", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.title("Relevance PDF-"+region, fontsize=14)
    plt.xticks(sorted(set(x)))  # 确保 x 轴显示所有的离散值
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig('Data_overview/'+region+'/relevance.pdf', format='pdf')

# Part Weighted Centrality - embedding the intrinsic relevance of nodes and directions for pipes
def weighted_degree_centrality(graph, relevance):
    """
    计算加权版的 degree centrality，考虑节点的重要性。
    
    参数：
    - graph: networkx 图对象
    - relevance: 节点重要性字典，key 为节点，value 为对应的重要性
    
    返回：
    - weighted_centrality: 字典，节点 -> 加权 degree centrality
    """
    # 初始化加权 degree centrality 字典
    weighted_centrality = {}
    
    for node in graph.nodes:
        # 获取当前节点的邻居
        neighbors = graph.neighbors(node)
        # 加权 degree centrality 为邻居重要性之和
        centrality = sum(relevance.get(neighbor, 0) for neighbor in neighbors)
        weighted_centrality[node] = centrality / (len(graph.nodes)-1)
    
    return weighted_centrality

def weighted_harmonic_centrality(graph, relevance):
    """
    计算加权谐波中心性 (Weighted Harmonic Centrality)-normalized version
    
    参数：
    - graph: networkx 图对象
    - relevance: 节点重要性字典，key 为节点，value 为重要性
    
    返回：
    - harmonic_centrality: 字典，节点 -> 加权谐波中心性
    """
    # 初始化谐波中心性字典
    harmonic_centrality = {node: 0 for node in graph.nodes}
    
    # 计算所有节点对之间的最短路径长度
    shortest_paths = dict(nx.shortest_path_length(graph, weight='weight'))
    
    # 计算加权谐波中心性
    for v in graph.nodes:
        for u in graph.nodes:
            if u != v:
                # 获取从 v 到 u 的最短路径距离
                distance = shortest_paths.get(v, {}).get(u, float('inf'))
                if distance != float('inf') and relevance.get(u, 0) > 0:
                    harmonic_centrality[v] += relevance[u] / distance
    
    # 标准化处理
    normalized_harmonic_centrality = {node: centrality / (len(graph.nodes) - 1) 
                                      for node, centrality in harmonic_centrality.items()}
    
    return normalized_harmonic_centrality

def weighted_betweenness_centrality(graph, relevance):
    """
    计算加权中介中心性 (Weighted Betweenness Centrality)。
    
    参数：
    - graph: networkx 图对象
    - relevance: 节点重要性字典，key 为节点，value 为重要性
    - normalized: 是否进行归一化（默认 True，结果除以标准化因子）
    
    返回：
    - betweenness_centrality: 字典，节点 -> 加权中介中心性
    """
    # 初始化中介中心性字典
    betweenness_centrality = {node: 0 for node in graph.nodes}
    
    # 遍历所有节点作为源节点
    for source in graph.nodes:
        # 单源最短路径长度和路径数量
        shortest_paths_length = nx.single_source_dijkstra_path_length(graph, source, weight='weight')
        shortest_paths = nx.single_source_dijkstra_path(graph, source, weight='weight')
        
        # 遍历所有目标节点
        for target in graph.nodes:
            if source == target:
                continue
        
            # 获取 source 到 target 的最短路径
            if target not in shortest_paths:
                continue
            path = shortest_paths[target]

            # 累加路径上的节点对中介中心性贡献
            for i, node in enumerate(path[1:-1]):  # 排除起点和终点
                betweenness_centrality[node] += (
                    relevance[source] * relevance[target] / len(path)
                )

    scale = (len(graph.nodes) - 1) * (len(graph.nodes) - 2)  # 无向图的标准化因子
    for node in betweenness_centrality:
        betweenness_centrality[node] /= scale
    
    return betweenness_centrality

# Difference between real network and binary tree
def count_confluence_pipes(graph):
    """
    统计网络中各类汇聚点（管道汇聚数量）的分布
    Parameters:
    - graph (nx.DiGraph): 有向图，表示网络
    
    Returns:
    - confluence_stats (dict): 每种汇聚数量对应的节点数量，{入边数量: 节点数}
    """
    # 找出所有汇聚点（入度 >= 1 的节点）
    confluence_nodes = {node: graph.in_degree(node) for node in graph.nodes if graph.in_degree(node) >= 1}
    
    # 汇总不同入边数量的节点个数
    confluence_stats = Counter(confluence_nodes.values())
    
    return dict(confluence_stats)

def plot_confluence_pdf(confluence_stats, region):
    """
    基于管道汇聚统计的字典绘制概率密度函数 (PDF)
    Parameters:
    - confluence_stats (dict): {管道汇聚数量: 节点数量}
    """
    # 数据准备
    x = np.array(list(confluence_stats.keys()))  # 汇聚数量
    y = np.array(list(confluence_stats.values()))  # 节点数量
    
    # 计算 PDF
    total_count = y.sum()  # 总节点数
    pdf = y / total_count  # 概率密度值

    # 绘制 PDF
    plt.figure(figsize=(8, 6))
    plt.bar(x, pdf, color="skyblue", width=0.6)
    plt.xlabel("Confluence", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.title("Confluence PDF-"+region, fontsize=14)
    plt.xticks(x)  # 显示离散的 x 值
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

    # Create a directed graph
    tree = nx.DiGraph()

    # Add nodes and edges
    for i in range(num_nodes):
        left_child = 2 * i + 1
        right_child = 2 * i + 2

        # Add edges from children to the parent
        if left_child < num_nodes:
            tree.add_edge(left_child, i)
        if right_child < num_nodes:
            tree.add_edge(right_child, i)

    return tree

# For confluence count
def create_binary_tree(num_nodes):
    """
    根据给定节点数量生成一个标准二叉树
    Parameters:
    - num_nodes (int): 节点总数
    
    Returns:
    - tree (nx.DiGraph): 标准二叉树的有向图
    """
    # 计算二叉树的高度 h，使得 (2^(h+1) - 1) >= num_nodes
    height = 0
    while (2 ** (height + 1) - 1) < num_nodes:
        height += 1
    
    # 创建标准二叉树
    tree = nx.balanced_tree(r=2, h=height, create_using=nx.DiGraph())
    
    # 修剪多余的节点
    if len(tree.nodes) > num_nodes:
        excess_nodes = list(tree.nodes)[num_nodes:]
        tree.remove_nodes_from(excess_nodes)
    
    return tree

def count_non_leaf_nodes_and_confluence_stats(tree):
    """
    统计非叶子节点数量并生成汇聚管道数量字典
    Parameters:
    - tree (nx.DiGraph): 标准二叉树的有向图
    
    Returns:
    - non_leaf_count (int): 非叶子节点数量
    - confluence_stats (dict): {出度: 节点数量}
    """
    confluence_stats = {}

    # 遍历节点，统计出度和非叶子节点
    for node in tree.nodes:
        out_degree = tree.out_degree(node)  # 节点的出度
        if out_degree > 0:  # 非叶子节点
            if out_degree not in confluence_stats:
                confluence_stats[out_degree] = 0
            confluence_stats[out_degree] += 1
    
    return confluence_stats

if __name__=='__main__': 

    parser = argparse.ArgumentParser(usage="it's usage tip.", description="Analyze one network")

    # add params
    parser.add_argument("--outfile",type=str,default="network_indicators.csv",help="File stored results") 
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

    print(f"Centrality part analysis")
    degreecentrality = nx.degree_centrality(graph)
    dgree_centralization = calculate_network_centralization(degreecentrality)
    betweencentrality = nx.degree_centrality(graph)
    betweenness_centralization = calculate_network_centralization(betweencentrality)
    harmoniccentrality = normalized_harmonic_centrality(graph)
    harmonic_centralization = calculate_network_centralization(harmoniccentrality)
    
    print(f"Diversity part analysis")
    heterogeneity = calculate_heterogeneity(graph)

    print(f"Hierachy part analysis")
    relevance = compute_horton_stream_hierarchy(graph)
    threshold = 3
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

    print(f"Weighted centrality part analysis")
    weighted_degreecentrality = weighted_degree_centrality(graph, relevance)
    weighted_dgree_centralization = calculate_network_centralization(weighted_degreecentrality)

    weighted_harmoniccentrality = weighted_harmonic_centrality(graph, relevance)
    weighted_harmonic_centralization = calculate_network_centralization(weighted_harmoniccentrality)

    weighted_betweennesscentrality = weighted_betweenness_centrality(graph, relevance)
    weighted_betweenness_centralization = calculate_network_centralization(weighted_betweennesscentrality)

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
        region, num_components, ratio_size, density, diameter, efficiency, avg_path_length, degree_assortativity,
        dgree_centralization, betweenness_centralization, harmonic_centralization, weighted_dgree_centralization,
        weighted_harmonic_centralization, weighted_betweenness_centralization, main_contribution, heterogeneity,
        relevance_difference, confluence_difference
    ]

    # Check if the file exists
    file_exists = os.path.isfile(output_file)

    # Column names
    column_names = [
        'region', 'number_of_component', 'rate_of_largest_component', 'density', 'diameter', 'efficiency',
        'average_path_length', 'assortativity', 'degree_centralization', 'betweenness_centralization',
        'harmonic_centralization', 'weighted_degree_centralization', 'weighted_harmonic_centralization',
        'weighted_betweenness_centralization', 'main_contribution', 'heterogeneity', 'relevance_difference',
        'confluence_difference'
    ]

    # Write data to CSV
    with open(output_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(column_names)  # Write header if the file does not exist
        writer.writerow(row)  # Append the row