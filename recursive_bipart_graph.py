
import networkx as nx
from collections import defaultdict
import matplotlib.pyplot as plt
import argparse
import random

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',
                        type=int,
                        default=42,
    )
    return parser.parse_args()


def gen_subgraph(partition, graph):
    subgraph_A = nx.Graph()
    subgraph_B = nx.Graph()

    # Add nodes and edges to each subgraph based on the partition
    for node, part in partition.items():
        if part == 'A':
            subgraph_A.add_node(node)
            for neighbor in graph.neighbors(node):
                if partition[neighbor] == 'A':
                    # Copy edge weight if it exists
                    if graph.has_edge(node, neighbor):
                        weight = graph[node][neighbor].get('weight', 1.0)  # Default weight is 1.0 if not specified
                        subgraph_A.add_edge(node, neighbor, weight=weight)
        else:
            subgraph_B.add_node(node)
            for neighbor in graph.neighbors(node):
                if partition[neighbor] == 'B':
                    # Copy edge weight if it exists
                    if graph.has_edge(node, neighbor):
                        weight = graph[node][neighbor].get('weight', 1.0)  # Default weight is 1.0 if not specified
                        subgraph_B.add_edge(node, neighbor, weight=weight)

    return subgraph_A, subgraph_B


def fm_algorithm_weighted(graph, max_iterations=100):
    # Initialize partitions
    nodes = list(graph.nodes())
    half = len(nodes) // 2
    partition = {node: 'A' if i < half else 'B' for i, node in enumerate(nodes)}
    
    # Calculate initial cut size (sum of weights of edges crossing the partition)
    def calculate_cut_size():
        return sum(graph[u][v].get('weight', 1) for u, v in graph.edges() if partition[u] != partition[v])
    
    best_cut_size = calculate_cut_size()
    best_partition = partition.copy()

    for _ in range(max_iterations):
        # Calculate gains for all nodes
        gains = {}
        for node in nodes:
            gain = 0
            for neighbor in graph.neighbors(node):
                weight = graph[node][neighbor].get('weight', 1)
                if partition[node] == partition[neighbor]:
                    gain -= weight
                else:
                    gain += weight
            gains[node] = gain

        # Find the node with the maximum gain
        max_gain_node = max(gains, key=gains.get)
        if gains[max_gain_node] <= 0:
            break  # No further improvement possible

        # Move the node to the other partition
        partition[max_gain_node] = 'B' if partition[max_gain_node] == 'A' else 'A'

        # Update gains for neighbors
        for neighbor in graph.neighbors(max_gain_node):
            weight = graph[max_gain_node][neighbor].get('weight', 1)
            if partition[neighbor] == partition[max_gain_node]:
                gains[neighbor] -= weight
            else:
                gains[neighbor] += weight

        # Check if the new partition is better
        current_cut_size = calculate_cut_size()
        if current_cut_size < best_cut_size:
            best_cut_size = current_cut_size
            best_partition = partition.copy()

    return best_partition, best_cut_size


def fm_algorithm(graph, max_iterations=100):
    # Initialize partitions
    nodes = list(graph.nodes())
    half = len(nodes) // 2
    partition = {node: 'A' if i < half else 'B' for i, node in enumerate(nodes)}
    
    # Calculate initial cut size
    def calculate_cut_size():
        return sum(1 for u, v in graph.edges() if partition[u] != partition[v])
    
    best_cut_size = calculate_cut_size()
    best_partition = partition.copy()

    for _ in range(max_iterations):
        # Calculate gains for all nodes
        gains = {}
        for node in nodes:
            gain = 0
            for neighbor in graph.neighbors(node):
                if partition[node] == partition[neighbor]:
                    gain -= 1
                else:
                    gain += 1
            gains[node] = gain

        # Find the node with the maximum gain
        max_gain_node = max(gains, key=gains.get)
        if gains[max_gain_node] <= 0:
            break  # No further improvement possible

        # Move the node to the other partition
        partition[max_gain_node] = 'B' if partition[max_gain_node] == 'A' else 'A'

        # Update gains for neighbors
        for neighbor in graph.neighbors(max_gain_node):
            if partition[neighbor] == partition[max_gain_node]:
                gains[neighbor] -= 1
            else:
                gains[neighbor] += 1

        # Check if the new partition is better
        current_cut_size = calculate_cut_size()
        if current_cut_size < best_cut_size:
            best_cut_size = current_cut_size
            best_partition = partition.copy()

    return best_partition, best_cut_size


def hierarchical_static_mapping(graph, num_partitions):
    cnt = 0

    def recursive_bipartition(graph, num_partitions):
        nonlocal cnt
        if num_partitions == 1:
            return [graph]

        # Use Fiduccia-Mattheyses to bipartition the graph
        best_partition, best_cut_size = fm_algorithm(graph)
        subgraph_a, subgraph_b = gen_subgraph(best_partition, graph)

        #plot(subgraph_a, f'/Users/bytedance/Desktop/tmp/{cnt}.png')
        #cnt+=1
        #plot(subgraph_b, f'/Users/bytedance/Desktop/tmp/{cnt}.png')
        #cnt+=1

        # Recursively partition each subgraph
        sub_part1 = recursive_bipartition(subgraph_a, num_partitions // 2)
        sub_part2 = recursive_bipartition(subgraph_b, num_partitions // 2)
        return sub_part1 + sub_part2

    # Perform recursive bipartitioning
    partitions = recursive_bipartition(graph, num_partitions)

    # Assign each partition to a processor
    processor_assignment = {}
    for i, partition in enumerate(partitions):
        for node in partition.nodes():
            processor_assignment[node] = i
    return processor_assignment

def plot(graph, path=None):
    #pos = nx.spring_layout(graph)
    #pos = nx.kamada_kawai_layout(graph)
    pos = {node: (node % n_col, -(node // n_col)) for node in graph.nodes()}

    nx.draw_networkx_nodes(graph, pos, node_color='lightblue', node_size=500)
    nx.draw_networkx_edges(graph, pos, edge_color='black', width=1.5)  # Setting edge color to black and width to 1.5
    nx.draw_networkx_labels(graph, pos, font_size=12, font_color='red', font_family='sans-serif')

    edge_labels = nx.get_edge_attributes(graph, 'weight')
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=8)

    #nx.draw(graph, pos, with_labels=True, node_size=200, node_color='lightblue', font_size=8)
    if path is None:
        plt.show()
    else:
        plt.savefig(path)
        plt.close()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)
    
    n_row = 4
    n_col = 2
    graph = nx.Graph()
    graph.add_nodes_from([i for i in range(n_row * n_col)])
    for i in range(n_row):
        for j in range(n_col):
            node = i * n_col + j

            #print(node, node-1, node+1, node-n_col, node+n_col)
            if j < n_col - 1:
                graph.add_edge(node, node + 1)  # Add edge to the right node
            if i < n_row - 1:
                graph.add_edge(node, node + n_col)  # Add edge to the node below

    for u, v in graph.edges():
        weight = round(random.uniform(0, 1), 1) 
        graph[u][v]['weight'] = weight
    
    #plot(graph)

    # Number of partitions (processors)
    num_partitions = 4

    # Perform hierarchical static mapping
    mapping = hierarchical_static_mapping(graph, num_partitions)

    # Print the mapping of nodes to processors
    print("Node to Processor Mapping:")
    for node, processor in mapping.items():
        print(f"Node {node} -> Processor {processor}")# Example usage