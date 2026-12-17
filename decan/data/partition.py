import json

import numpy as np

from decan.config import format_value
from decan.data.missing import assign_missing_modalities
from decan.utils.logging import write_json

MAX_ATTEMPTS = 1000


def partition_path(paths, dataset, num_nodes, eta, rho, seed):
    name = f"{dataset}_N{num_nodes}_eta{format_value(float(eta))}_rho{format_value(float(rho))}_seed{seed}.json"
    return paths["partitions"] / name


def dirichlet_partition(labels, train, num_classes, num_nodes, eta, min_size, seed):
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng(seed + attempt)
        parts = [[] for _ in range(num_nodes)]
        for label in range(num_classes):
            ids = train[labels[train] == label]
            rng.shuffle(ids)
            proportions = rng.dirichlet(eta * np.ones(num_nodes))
            cuts = (np.cumsum(proportions) * len(ids)).astype(int)[:-1]
            for part, chunk in zip(parts, np.split(ids, cuts)):
                part.extend(chunk.tolist())
        if min(len(part) for part in parts) >= min_size:
            return parts, seed + attempt
    raise RuntimeError(f"no partition with at least {min_size} windows per node in {MAX_ATTEMPTS} attempts")


def validation_buffers(labels, val, parts, num_classes, seed):
    rng = np.random.default_rng(seed)
    val_by_class = [val[labels[val] == label] for label in range(num_classes)]
    buffers = []
    for part in parts:
        counts = np.bincount(labels[part], minlength=num_classes)
        target = max(1, int(round(0.1 * len(part))))
        wanted = np.floor(counts / counts.sum() * target + 0.5).astype(int)
        if wanted.sum() == 0:
            wanted[np.argmax(counts)] = 1
        buffer = []
        for label in range(num_classes):
            size = min(wanted[label], len(val_by_class[label]))
            if size > 0:
                buffer.extend(rng.choice(val_by_class[label], size=size, replace=False).tolist())
        if not buffer:
            raise RuntimeError("a node received an empty validation buffer")
        buffers.append(sorted(buffer))
    return buffers


def make_partition(config, paths, dataset, data):
    network, budget_config = config["network"], config["budgets"]
    num_nodes, seed = int(network["num_nodes"]), network["partition_seed"]
    eta, rho = float(network["eta"]), float(budget_config["rho"])
    path = partition_path(paths, dataset, num_nodes, eta, rho, seed)
    if path.exists():
        with open(path) as file:
            return json.load(file)
    labels, meta = data["labels"], data["meta"]
    num_classes, modalities = meta["n_classes"], meta["modalities"]
    parts, used_seed = dirichlet_partition(
        labels, np.asarray(data["split"]["train"]), num_classes, num_nodes, eta,
        network["min_train_per_node"], seed,
    )
    buffers = validation_buffers(labels, np.asarray(data["split"]["val"]), parts, num_classes, seed + 7)
    tiers = budget_config["tiers"]
    budgets = [tiers[i % len(tiers)] for i in range(num_nodes)]
    missing = assign_missing_modalities(num_nodes, modalities, budgets, tiers, rho, seed)
    partition = {
        "dataset": dataset,
        "num_nodes": num_nodes,
        "eta": eta,
        "rho": rho,
        "seed_requested": seed,
        "seed_used": used_seed,
        "nodes": [
            {
                "id": i,
                "train": sorted(parts[i]),
                "val": buffers[i],
                "budget": budgets[i],
                "modalities": [m for m in modalities if m != missing.get(i)],
                "missing": missing.get(i),
                "class_counts": np.bincount(labels[parts[i]], minlength=num_classes).tolist(),
            }
            for i in range(num_nodes)
        ],
    }
    write_json(partition, path)
    return partition
