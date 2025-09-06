from collections import Counter
import argparse
import pickle
import networkx as nx
import numpy as np
from scipy.stats import wasserstein_distance
import os
import csv
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import re
import math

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

def compute_bifurcation_ratio(order):
    # 统计各个层级的节点数量
    order_counts = Counter(order.values())
    
    # 计算每个层级的分叉比 n_i / n_{i+1}
    bifurcation_ratios = []
    unique_orders = sorted(order_counts.keys())
    
    for i in range(len(unique_orders) - 1):
        ni = order_counts[unique_orders[i]]
        ni_plus_1 = order_counts[unique_orders[i + 1]]
        
        if ni_plus_1 > 0:  # 避免除以零
            bifurcation_ratios.append(ni / ni_plus_1)
    print(bifurcation_ratios)
    # 计算平均分叉比
    if bifurcation_ratios:
        return sum(bifurcation_ratios) / len(bifurcation_ratios)
    else:
        return None  # 如果没有计算出分叉比，返回 None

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

def create_2seg_binary_tree(num_nodes):
    """
    根据给定节点数量生成一个二叉树，使得大多数 segment 长度为 2。
    Parameters:
    - num_nodes (int): 节点总数
    
    Returns:
    - result_tree (nx.DiGraph): 二叉树有向图，倒转版本，边从叶子节点指向根节点
    """
    tree = nx.DiGraph()
    if num_nodes == 0:
        return tree
    
    tree.add_node(0)  # 根节点
    node_id = 1
    queue = [0]  # 维护当前可连接的父节点
    
    while node_id < num_nodes:
        parent = queue.pop(0)
        
        left_child = node_id
        if left_child < num_nodes:
            tree.add_edge(parent, left_child)
            node_id += 1
            left_left_child = node_id
            if left_left_child < num_nodes:
                tree.add_edge(left_child, left_left_child)
                queue.append(left_left_child)
                node_id += 1
        
        right_child = node_id
        if right_child < num_nodes:
            tree.add_edge(parent, right_child)
            node_id += 1
            right_right_child = node_id
            if right_right_child < num_nodes:
                tree.add_edge(right_child, right_right_child)
                queue.append(right_right_child)
                node_id += 1

    result_tree = tree.reverse()
    return result_tree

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

def compute_main_stem_contribution(relevance):
    """
    计算主干贡献度
    Parameters:
    - relevance (dict): 节点的内在关联值 {node: relevance}.
    - threshold (int): 定义主干节点的关联值阈值.
    
    Returns:
    - float: 主干贡献度.
    """
    stem_value = max(relevance.values())
    print(stem_value)
    #total_relevance = sum(relevance.values())
    main_branch_relevance = sum(r for r in relevance.values() if r == stem_value)
    return main_branch_relevance 

def count_relevance_differences(G, relevance):
    diff_counter = Counter()  # 统计 (最大 - 第二大 relevance) 差值的出现次数
    diff_list = []  # 用于存储所有计算出的差值

    for node in G.nodes():
        in_edges = list(G.predecessors(node))  # 获取入边的起点
        if len(in_edges) >= 2:  # 只有当支流数量 >= 2 时才考虑
            rel_values = sorted(relevance[n] for n in in_edges)  # 获取并排序
            max_rel = rel_values[-1]  # 最大值
            second_max_rel = rel_values[-2]  # 第二大值
            diff = max_rel - second_max_rel  # 计算差值
            
            diff_counter[diff] += 1  # 计数
            diff_list.append(diff)  # 记录所有差值

    mean_diff = sum(diff_list) / len(diff_list) if diff_list else None  # 计算均值

    return dict(diff_counter), mean_diff

def plot_pdf_relevance(confluence_stats, region):
    """
    基于网络节点RC统计的字典绘制概率密度函数 (PDF) 。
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
    plt.xlabel("Relevance Contrast", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.title("Relevance Contrast PDF-"+region, fontsize=14)
    plt.xticks(sorted(set(x)))  # 确保 x 轴显示所有的离散值
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig('Data_overview/'+region+'/relevance contrast.pdf', format='pdf')

def get_diff_stats_dict(region_list, base_path='DATA/real_life_case_network/'):
    """
    遍历多个区域，返回 {region: diff_stats} 的字典，供比较分析使用。

    参数:
    - region_list: list[str]，区域名称列表
    - base_path: str，网络文件的基础路径，默认为 real_life_case_network 文件夹

    返回:
    - diff_stats_dict: dict[str, dict]，每个区域对应的 diff_stats（用于可视化）
    """
    diff_stats_dict = {}

    for region in region_list:
        graph_path = f'{base_path}{region}_prepared/pipe_{region}_clean_relabel.pkl'
        
        with open(graph_path, 'rb') as f:
            graph = pickle.load(f)

        # 计算该区域的 relevance 差值统计
        real_relevance = compute_horton_stream_hierarchy(graph)
        real_diff_stats, _ = count_relevance_differences(graph, real_relevance)

        diff_stats_dict[region] = real_diff_stats

    return diff_stats_dict

def plot_violin_diff_distribution(diff_stats_dict, title="PDF Distribution by Region"):
    """
    使用 Violin Plot 可视化多个区域的差值分布 PDF（适合区域较多的情况）

    参数：
    - diff_stats_dict: dict[str, dict]，每个区域的 {差值: 频数}
    """
    # 将 diff_stats_dict 转换为扁平化的 dataframe
    data = []
    for region, stats in diff_stats_dict.items():
        for diff, count in stats.items():
            data.extend([{"Region": region, "Difference": diff}] * count)

    df = pd.DataFrame(data)

    plt.figure(figsize=(14, 6))
    sns.violinplot(data=df, x="Region", y="Difference", inner="box", scale="width", cut=0)
    plt.xticks(rotation=45)
    plt.title(title)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

def get_converging_nodes_with_diff(region_list, base_path='DATA/real_life_case_network/'):
    """
    返回每个区域的汇聚点及其对应的 relevance 差值（max - second max）。

    参数:
    - region_list: list[str]，区域名列表
    - base_path: str，区域图文件所在路径

    返回:
    - region_converging_info: dict[str, dict[node_id, diff_value]]
    - relevance_info: dict[str, dict[node_id, rel_value]]
    """

    region_converging_info = {}
    relevance_info = {}
    for region in region_list:
        # 加载图
        graph_path = f'{base_path}{region}_prepared/pipe_{region}_clean_relabel.pkl'
        with open(graph_path, 'rb') as f:
            graph = pickle.load(f)

        # 计算该区域的 relevance
        relevance = compute_horton_stream_hierarchy(graph)
        # 查找每个入度≥2 的节点，并计算差值
        node_diff_dict = {}
        
        for node in graph.nodes:
            in_nodes = list(graph.predecessors(node))
            if len(in_nodes) >= 2:
                rel_values = sorted(relevance[n] for n in in_nodes)
                diff = rel_values[-1] - rel_values[-2]
                node_diff_dict[node] = diff

        region_converging_info[region] = node_diff_dict
        relevance_info[region] = relevance

    return region_converging_info, relevance_info

def get_sensor_place(path, region, size):

    with open(path, 'rb') as origin:
        if region == 'HKIWS' or 'KL':
            data = pickle.load(origin)[3999]
        else:
            data = pickle.load(origin)[9999]  # 根据迭代次数调整

    # 计算覆盖率阈值
    if size % 2 == 0:
        threshold = size // 2
    else:
        threshold = size // 2 + 1

    # 筛选覆盖率 > 50% 的 plan
    filtered_plans = [plan for plan in data if plan[1] <= -threshold]

    # 解析成三目标值
    sensor_costs = [int(plan[0]) for plan in filtered_plans]
    coverages = [-plan[1] for plan in filtered_plans]
    search_costs = [plan[2] for plan in filtered_plans]

    Xs = np.asarray(search_costs)
    Ys = np.asarray(coverages)
    Zs = np.asarray(sensor_costs)

    # 根据搜索成本和覆盖率排序
    sorted_indices = np.lexsort((Ys, Xs))
    Xs = Xs[sorted_indices]
    Ys = Ys[sorted_indices]
    Zs = Zs[sorted_indices]
    filtered_plans = [filtered_plans[i] for i in sorted_indices]

    # 计算 Pareto front
    pareto_indices = [0]
    last_y = Ys[0]
    for i in range(1, len(Ys)):
        if Ys[i] > last_y:
            pareto_indices.append(i)
            last_y = Ys[i]

    # 提取对应的 sensor 放置节点 ID
    pareto_x = Xs[pareto_indices]
    pareto_y = Ys[pareto_indices] / size  # 归一化为 0–1
    placements = [filtered_plans[i][3] for i in pareto_indices]

    return {
        "placements": placements,
        "search_costs": pareto_x.tolist(),
        "coverage_ratio": pareto_y.tolist()
    }

def get_region_name_from_path(path):
    match = re.search(r'real_life_case_nsga_no_dup/([^/]+)/', path)
    return match.group(1) if match else None

def compute_sensor_on_converging_ratio(region_converging_nodes, region_results):
    """计算每个区域中 sensor 放置点的 relevance contrast均值（对每个 Pareto 方案求平均）"""
    region_ratios = {}
    for region, result in region_results.items():
        converging = region_converging_nodes[region]
        ratios = []
        for placement in result['placements']:
            plan_diff = 0
            for node in placement:
                if node in converging.keys():
                    plan_diff += converging.get(node)
            ratios.append(plan_diff / len(placement) if placement else 0)
        
        region_ratios[region] = np.mean(ratios) if ratios else 0
    return region_ratios

def compute_sensor_relevance_average(region_relevance, region_results):
    """计算每个区域中 sensor 放置点的 relevance contrast均值（对每个 Pareto 方案求平均）"""
    relev_ratios = {}
    for region, result in region_results.items():
        relevance = region_relevance[region]
        ratios = []
        for placement in result['placements']:
            plan_rel = 0
            for node in placement:
                plan_rel += relevance.get(node)
            ratios.append(plan_rel / len(placement) if placement else 0)
        
        relev_ratios[region] = np.mean(ratios) if ratios else 0
    return relev_ratios

def compute_ratio_by_search_cost(region_converging_nodes, region_results):
    """
    计算每个 Pareto 解中，sensor 放在汇聚点的比例及其对应的搜索成本。

    返回：
    - region_ratio_by_cost: dict[str, list[tuple(search_cost, ratio)]]
    """
    region_ratio_by_cost = {}
    for region, result in region_results.items():
        converging = region_converging_nodes[region]
        ratio_cost_pairs = []
        for placement, cost in zip(result['placements'], result['search_costs']):
            plan_diff = 0
            for node in placement:
                if node in converging.keys():
                    plan_diff += converging.get(node)
            ratio = plan_diff / len(placement) if placement else 0
            ratio_cost_pairs.append((cost, ratio))
        region_ratio_by_cost[region] = ratio_cost_pairs
    return region_ratio_by_cost

def compute_relevance_by_search_cost(region_relevance, region_results):
    """
    计算每个 Pareto 解中，sensor 放置点的 relevance contrast均值

    返回：
    - region_ratio_by_cost: dict[str, list[tuple(search_cost, ratio)]]
    """
    region_ratio_by_cost = {}
    for region, result in region_results.items():
        relevance = region_relevance[region]
        ratio_cost_pairs = []
        for placement, cost in zip(result['placements'], result['search_costs']):
            plan_rel = 0
            for node in placement:
                plan_rel += relevance.get(node)
            ratio = plan_rel / len(placement) if placement else 0
            ratio_cost_pairs.append((cost, ratio))
        region_ratio_by_cost[region] = ratio_cost_pairs
    return region_ratio_by_cost


if __name__=='__main__': 
    region_size_list = [4110,12043,678,6616,1151,7737,18220,579,1509,1164,5927,2972,2409,23226,993,1422,2481,1100,24083]   #请修改区域大小
    region_path_list = ['TESTOUTPUT/real_life_case_nsga_no_dup/TM/gen_10000_mp0.10_cp0.80_up41_low41_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/ST/gen_10000_mp0.10_cp0.80_up120_low120_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/LTI/gen_10000_mp0.10_cp0.80_up7_low7_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/YL/gen_10000_mp0.10_cp0.80_up66_low66_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/STK/gen_10000_mp0.10_cp0.80_up12_low12_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/ND/gen_10000_mp0.10_cp0.80_up77_low77_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/TaiP/gen_10000_mp0.10_cp0.80_up182_low182_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/MW/gen_10000_mp0.10_cp0.80_up6_low6_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/CC/gen_10000_mp0.10_cp0.80_up15_low15_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/TWW/gen_10000_mp0.10_cp0.80_up12_low12_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/KT/gen_10000_mp0.10_cp0.80_up59_low59_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/SK/gen_10000_mp0.10_cp0.80_up30_low30_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/TKO/gen_10000_mp0.10_cp0.80_up24_low24_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/KL/gen_4000_mp0.10_cp0.80_up232_low232_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/HKIECW/gen_10000_mp0.10_cp0.80_up10_low10_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/HKIESKW/gen_10000_mp0.10_cp0.80_up14_low14_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/LIL/gen_10000_mp0.10_cp0.80_up25_low25_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/SL/gen_10000_mp0.10_cp0.80_up11_low11_cc0/0/solution.pkl',
                        'TESTOUTPUT/real_life_case_nsga_no_dup/HKIWS/gen_4000_mp0.10_cp0.80_up241_low241_cc0/0/solution.pkl',
                        ]

    region_list = [get_region_name_from_path(p) for p in region_path_list]
    # region_converging_nodes, relevance_nodes = get_converging_nodes_with_diff(region_list)
    # print(relevance_nodes.keys())
    # region_results = {}
    # for region, path, size in zip(region_list, region_path_list, region_size_list):
    #     region_results[region] = get_sensor_place(path, region, size)

    #sensor_diff_ratios = compute_sensor_on_converging_ratio(region_converging_nodes, region_results)
    #sensor_rel_ratios = compute_sensor_relevance_average(relevance_nodes, region_results)
    
    # X = list(sensor_rel_ratios.values())

    # sensor_ratios_df = pd.DataFrame(list(sensor_rel_ratios.items()), columns=['Region', 'Average_Sensor_Rel'])

    # 存储为 CSV 文件
    #sensor_ratios_df.to_csv('sensor_rels.csv', index=False)


    # 新增：计算每个区域中 ratio 随 search cost 的变化
    #sensor_ratios_by_cost = compute_ratio_by_search_cost(region_converging_nodes, region_results)
    #sensor_ratios_by_cost = compute_relevance_by_search_cost(relevance_nodes, region_results)

    # 把所有线都画到一张图里
    # for region, pairs in sensor_ratios_by_cost.items():
    #     costs, ratios = zip(*pairs)
    #     plt.plot(costs, ratios, marker='o', label=region)

    # plt.xlabel('Search Cost')
    # plt.ylabel('Sensor Ratio on Converging Nodes')
    # plt.title('Sensor Placement Ratio vs. Search Cost')
    # plt.legend()
    # plt.grid(True)
    # plt.show()

    # 画子图
    # n_regions = len(sensor_ratios_by_cost)
    # n_cols = 4
    # n_rows = math.ceil(n_regions / n_cols)

    # fig, axs = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows), sharex=True, sharey=True)
    # axs = axs.flatten()  # 将二维的 axs 展平成一维，便于索引

    # for idx, (region, pairs) in enumerate(sensor_ratios_by_cost.items()):
    #     costs, ratios = zip(*pairs)
    #     ax = axs[idx]
    #     ax.plot(costs, ratios, marker='o', markersize=3)
    #     ax.set_title(region)
    #     ax.grid(True)

    # # 隐藏多余的子图（比如只画了 19 个区域，但 subplot 创建了 20 个）
    # for j in range(idx + 1, len(axs)):
    #     fig.delaxes(axs[j])

    # # 添加总标题和轴标签
    # fig.supxlabel('Search Cost')
    # fig.supylabel('Average Relevance of Sensor Placement Points')

    # plt.tight_layout(rect=[0, 0, 1, 0.98])
    # plt.savefig("Figures/average_relevance_change.pdf")
    # plt.show()

    '''
    # 画RC分布图
    for region in region_list:
        graph_file = 'DATA/real_life_case_network/'+region+'_prepared/pipe_'+region+'_clean_relabel.pkl'
        graph_data = open(graph_file,'rb')
        graph = pickle.load(graph_data)
        
        real_relevance = compute_horton_stream_hierarchy(graph)
        real_relevance_count = relevance_count(real_relevance)
        real_diff_stats, real_mean_diff = count_relevance_differences(graph, real_relevance)
        plot_pdf_relevance(real_diff_stats, region)   
    '''

    '''
    # indicator calculation part
    parser = argparse.ArgumentParser(usage="it's usage tip.", description="Analyze one network")

    # add params
    parser.add_argument("--region",type=str,default="TM",help="The region of the data")

    args = parser.parse_args() 

    region=args.region

    graph_file = 'DATA/real_life_case_network/'+region+'_prepared/pipe_'+region+'_clean_relabel.pkl'
    graph_data = open(graph_file,'rb')
    graph = pickle.load(graph_data)
    
    real_relevance = compute_horton_stream_hierarchy(graph)
    real_relevance_count = relevance_count(real_relevance)
    real_diff_stats, real_mean_diff = count_relevance_differences(graph, real_relevance)
    
    tree = create_2seg_binary_tree(graph.number_of_nodes())
    #tree = generate_binary_tree(graph.number_of_nodes())
    tree_relevance = compute_horton_stream_hierarchy(tree)
    tree_relevance_count = relevance_count(tree_relevance)

    
    tree_diff_stats, tree_mean_diff = count_relevance_differences(tree, tree_relevance)
    real_diff_rel = np.array(list(real_diff_stats.keys()))  
    real_count_rel = np.array(list(real_diff_stats.values()))
    tree_diff_rel = np.array(list(tree_diff_stats.keys()))  
    tree_count_rel = np.array(list(tree_diff_stats.values()))
    diff_difference = wasserstein_distance(real_diff_rel,tree_diff_rel,real_count_rel,tree_count_rel)
    
    main_stem_sum = compute_main_stem_contribution(real_relevance)
    #print(stem_prop)
    
    row = [
        region, main_stem_sum
    ]

    # Column names
    column_names = [
        'region', 'stem_sum'
    ]

    output_file = "Result/network_indicators_sum.csv"

    # Check if the file exists
    file_exists = os.path.isfile(output_file)

    # Write data to CSV
    with open(output_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(column_names)  # Write header if the file does not exist
        writer.writerow(row)  # Append the row
    '''

