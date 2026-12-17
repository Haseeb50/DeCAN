import json

import networkx as nx
import numpy as np

from decan.config import format_value
from decan.utils.logging import write_json

MAX_ATTEMPTS = 10000


def topology_path(paths, name, num_nodes, rho, seed):
    return paths["partitions"] / f"graph_{name}_N{num_nodes}_rho{format_value(float(rho))}_seed{seed}.json"


def connected_regular_graph(degree, num_nodes, owners, seed):
    for attempt in range(MAX_ATTEMPTS):
        graph = nx.random_regular_graph(degree, num_nodes, seed=seed + attempt)
        if nx.is_connected(graph) and all(nx.is_connected(graph.subgraph(nodes)) for nodes in owners if nodes):
            return graph, seed + attempt
    raise RuntimeError("no connected random regular graph found")


def make_topology(config, paths, partition):
    network = config["network"]
    name, seed, num_nodes = network["topology"], network["topology_seed"], partition["num_nodes"]
    path = topology_path(paths, name, num_nodes, partition["rho"], seed)
    if path.exists():
        with open(path) as file:
            return json.load(file)
    nodes = partition["nodes"]
    modalities = sorted({modality for node in nodes for modality in node["modalities"]})
    owners = [[node["id"] for node in nodes if modality in node["modalities"]] for modality in modalities]
    used_seed = seed
    if name == "random4":
        graph, used_seed = connected_regular_graph(network["degree"], num_nodes, owners, seed)
    elif name == "ring":
        graph = nx.cycle_graph(num_nodes)
    elif name == "full":
        graph = nx.complete_graph(num_nodes)
    else:
        raise ValueError(f"unknown topology '{name}'; choose random4, ring or full")
    topology = {
        "name": name,
        "num_nodes": num_nodes,
        "seed_requested": seed,
        "seed_used": used_seed,
        "edges": sorted(sorted(edge) for edge in graph.edges()),
    }
    write_json(topology, path)
    return topology


def metropolis_hastings_weights(topology):
    num_nodes = topology["num_nodes"]
    degrees = np.zeros(num_nodes, int)
    for a, b in topology["edges"]:
        degrees[a] += 1
        degrees[b] += 1
    weights = np.zeros((num_nodes, num_nodes))
    for a, b in topology["edges"]:
        weights[a, b] = weights[b, a] = 1.0 / (1 + max(degrees[a], degrees[b]))
    weights[np.arange(num_nodes), np.arange(num_nodes)] = 1 - weights.sum(1)
    return weights
