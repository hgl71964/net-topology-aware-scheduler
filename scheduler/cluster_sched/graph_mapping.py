import networkx as nx
from collections import defaultdict
import matplotlib.pyplot as plt
import argparse
import random

from cluster_sched.cluster_topo import read_topo


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-f',
        type=str,
        default='data/topo-example',
        help='Path to topo.',
    )
    parser.add_argument(
        '--seed',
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
                        weight = graph[node][neighbor].get(
                            'weight',
                            1.0)  # Default weight is 1.0 if not specified
                        subgraph_A.add_edge(node, neighbor, weight=weight)
        else:
            subgraph_B.add_node(node)
            for neighbor in graph.neighbors(node):
                if partition[neighbor] == 'B':
                    # Copy edge weight if it exists
                    if graph.has_edge(node, neighbor):
                        weight = graph[node][neighbor].get(
                            'weight',
                            1.0)  # Default weight is 1.0 if not specified
                        subgraph_B.add_edge(node, neighbor, weight=weight)

    return subgraph_A, subgraph_B


def fm_algorithm_weighted(graph, max_iterations=100):
    # Initialize partitions
    nodes = list(graph.nodes())
    half = len(nodes) // 2
    partition = {
        node: 'A' if i < half else 'B'
        for i, node in enumerate(nodes)
    }

    # Calculate initial cut size (sum of weights of edges crossing the partition)
    def calculate_cut_size():
        return sum(graph[u][v].get('weight', 1) for u, v in graph.edges()
                   if partition[u] != partition[v])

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
        partition[
            max_gain_node] = 'B' if partition[max_gain_node] == 'A' else 'A'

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


def select_node_in_partition(graph, used_topo_node, topo_node_to_s1):
    for node in graph.nodes():
        if node not in used_topo_node:
            if node in topo_node_to_s1:
                # topo_node_to_s1 ensures we don't choose 'node' that is a switch
                return node

    # raise RuntimeError(
    #     f"All nodes are already mapped - graph: {graph.nodes()}")
    return None


def map_job_graph(
    job_graph,
    topo_graph,
    topo_graph_a,
    topo_graph_b,
    topo_node_to_s1,
):
    # job node -> 'A' or 'B'
    node2partition = {}
    # job node -> topo node
    job_node_to_topo_node = {}
    used_topo_node = set()

    # iterate all job nodes
    for node in job_graph.nodes():

        # get neighbor weight
        neighbor2weight = {}
        for neighbor in job_graph.neighbors(node):
            weight = job_graph[node][neighbor]['weight']
            neighbor2weight[neighbor] = weight

        # get cost
        comm_cost_a = 0
        comm_cost_b = 0
        frag_cost_a = 0
        frag_cost_b = 0

        ## if the node map to 'A'
        src = select_node_in_partition(topo_graph_a, used_topo_node,
                                       topo_node_to_s1)
        if src is None:
            comm_cost_a = float('inf')
        else:
            used_topo_node.add(src)
            for neighbor, weights in neighbor2weight.items():
                if neighbor in job_node_to_topo_node:
                    dst = job_node_to_topo_node[neighbor]

                    # get cost
                    topo_cost = nx.shortest_path_length(
                        topo_graph,
                        source=src,
                        target=dst,
                        weight='weight',
                    )
                    volume = weights
                    comm_cost_a += volume * topo_cost
                    #print(volume, topo_cost, comm_cost_a)
            used_topo_node.remove(src)

        ## if the node map to 'B'
        src = select_node_in_partition(topo_graph_b, used_topo_node,
                                       topo_node_to_s1)
        if src is None:
            comm_cost_b = float('inf')
        else:
            used_topo_node.add(src)
            for neighbor, weights in neighbor2weight.items():
                if neighbor in job_node_to_topo_node:
                    dst = job_node_to_topo_node[neighbor]

                    # get cost
                    topo_cost = nx.shortest_path_length(
                        topo_graph,
                        source=src,
                        target=dst,
                        weight='weight',
                    )
                    volume = weights
                    comm_cost_b += volume * topo_cost
                    #print(volume, topo_cost, comm_cost_b)
            used_topo_node.remove(src)

        # map
        if comm_cost_a + frag_cost_a <= comm_cost_b + frag_cost_b:
            src = select_node_in_partition(
                topo_graph_a,
                used_topo_node,
                topo_node_to_s1,
            )
            node2partition[src] = 'A'
        else:
            src = select_node_in_partition(
                topo_graph_b,
                used_topo_node,
                topo_node_to_s1,
            )
            node2partition[src] = 'B'
        if src is None:
            raise RuntimeError(f"All nodes are already mapped")
        job_node_to_topo_node[node] = src
        used_topo_node.add(src)

    return job_node_to_topo_node, node2partition


def hierarchical_static_mapping(job_graph, topo_graph, topo_node_to_s1):
    cnt = 0
    mapping = {}

    def recursive_bipartition(job_graph, topo_graph, topo_node_to_s1):
        nonlocal cnt, mapping
        if job_graph.number_of_nodes() == 0:
            return
        if job_graph.number_of_nodes() == 1:
            topo_node = select_node_in_partition(topo_graph, set(),
                                                 topo_node_to_s1)
            mapping[job_graph.nodes()[0]] = topo_node
            return
        if topo_graph.number_of_nodes() <= 1:
            raise RuntimeError(f"All nodes are already mapped")

        # bipart topo graph
        best_partition, best_cut_size = fm_algorithm_weighted(topo_graph)
        sub_topo_graph_a, sub_topo_graph_b = gen_subgraph(
            best_partition, topo_graph)

        # plot(sub_topo_graph_a, f'/Users/bytedance/Desktop/tmp/{cnt}.png')
        # cnt+=1
        # plot(sub_topo_graph_b, f'/Users/bytedance/Desktop/tmp/{cnt}.png')
        # cnt+=1
        # print(cnt, job_graph.number_of_nodes(), topo_graph.number_of_nodes())

        # bipart job graph
        job2topo, node2partition = map_job_graph(
            job_graph,
            topo_graph,
            sub_topo_graph_a,
            sub_topo_graph_b,
            topo_node_to_s1,
        )
        sub_job_graph_a, sub_job_graph_b = gen_subgraph(
            node2partition, job_graph)

        # job graph can be mapped to a topo-graph
        if sub_job_graph_a.number_of_nodes() == 0 or \
            sub_job_graph_b.number_of_nodes() == 0:
            for job_node, topo_node in job2topo.items():
                mapping[job_node] = topo_node
            return

        # Recursively partition each subgraph
        recursive_bipartition(sub_job_graph_a, sub_topo_graph_a,
                              topo_node_to_s1)
        recursive_bipartition(sub_job_graph_b, sub_topo_graph_b,
                              topo_node_to_s1)

    # Perform recursive bipartitioning
    recursive_bipartition(job_graph, topo_graph, topo_node_to_s1)
    return mapping


def plot(graph, n_col=None, path=None):
    if n_col is None:
        pos = nx.spring_layout(graph)
    else:
        pos = {
            node: (node % n_col, -(node // n_col))
            for node in graph.nodes()
        }
    #pos = nx.kamada_kawai_layout(graph)

    nx.draw_networkx_nodes(graph, pos, node_color='lightblue', node_size=500)
    nx.draw_networkx_edges(
        graph,
        pos,
        edge_color='black',
        width=1.5,
    )
    nx.draw_networkx_labels(
        graph,
        pos,
        font_size=12,
        font_color='red',
        font_family='sans-serif',
    )

    edge_labels = nx.get_edge_attributes(graph, 'weight')
    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_labels,
        font_size=8,
    )

    #nx.draw(graph, pos, with_labels=True, node_size=200, node_color='lightblue', font_size=8)
    if path is None:
        plt.show()
    else:
        plt.savefig(path)
    plt.close()


def build_job_graph(n_row, n_col, w1=1, w2=10):
    job_graph = nx.Graph()
    job_graph.add_nodes_from([i for i in range(n_row * n_col)])
    for i in range(n_row):
        for j in range(n_col):
            node = i * n_col + j
            if j < n_col - 1:
                # pp group
                job_graph.add_edge(node, node + 1, weight=w1)
            if i < n_row - 1:
                # dp group
                job_graph.add_edge(node, node + n_col, weight=w2)
    return job_graph


def build_topo_graph(topo):
    #topo_node_to_s1 = defaultdict(list)
    topo_node_to_s1 = {}
    idx = 0
    for k, v in topo.items():
        print(f'{k} -> {v}')
        for _ in range(v):
            topo_node_to_s1[idx] = k
            idx += 1

    # topo
    num_node = idx
    num_switch = len(topo)
    topo_graph = nx.Graph()
    topo_graph.add_nodes_from([i for i in range(num_node)])
    topo_graph.add_nodes_from(
        [i for i in range(num_node, num_node + num_switch)])

    # intra-minipod connection
    accu_node = 0
    for switch_id, (switch_name, nodes) in enumerate(topo.items()):
        start = accu_node
        end = accu_node + nodes

        for i in range(start, end):
            for j in range(i + 1, end):
                topo_graph.add_edge(i, j, weight=1)

        accu_node += nodes

    # node-to-s1
    accu_node = 0
    for switch_id, (switch_name, nodes) in enumerate(topo.items()):
        start = accu_node
        end = accu_node + nodes

        for i in range(start, end):
            topo_graph.add_edge(i, num_node + switch_id, weight=10)

        accu_node += nodes

    # inter-s1
    for i in range(num_node, num_node + num_switch):
        for j in range(i + 1, num_node + num_switch):
            topo_graph.add_edge(i, j, weight=10)

    #plot(topo_graph, f'/Users/bytedance/Desktop/tmp/topo.png')
    return topo_graph, topo_node_to_s1


def main():
    args = parse_args()
    random.seed(args.seed)

    topo = read_topo(args.f)

    job_graph = build_job_graph(6, 2)
    topo_graph, topo_node_to_s1 = build_topo_graph(topo)

    mapping = hierarchical_static_mapping(
        job_graph,
        topo_graph,
        topo_node_to_s1,
    )

    print("Node to Processor Mapping:")
    for node, processor in mapping.items():
        print(f"Node {node} -> Processor {processor}")


if __name__ == "__main__":
    main()
