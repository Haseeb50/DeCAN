import numpy as np


def assign_missing_modalities(num_nodes, modalities, budgets, tiers, rho, seed):
    rng = np.random.default_rng(seed)
    num_missing = int(round(rho * num_nodes))
    nodes_by_tier = [[i for i in range(num_nodes) if budgets[i] == tier] for tier in tiers]
    for nodes in nodes_by_tier:
        rng.shuffle(nodes)
    order = [
        nodes[position]
        for position in range(num_nodes)
        for nodes in nodes_by_tier
        if position < len(nodes)
    ]
    dropped = [j % len(modalities) for j in range(num_missing)]
    rng.shuffle(dropped)
    return {node: modalities[index] for node, index in zip(order[:num_missing], dropped)}


def make_availability_masks(num_samples, num_modalities, q_levels, seed):
    masks = {}
    for q in q_levels:
        rng = np.random.default_rng(seed)
        available = rng.random((num_samples, num_modalities)) >= q
        empty = ~available.any(1)
        while empty.any():
            available[empty] = rng.random((int(empty.sum()), num_modalities)) >= q
            empty = ~available.any(1)
        masks[float(q)] = available
    return masks
