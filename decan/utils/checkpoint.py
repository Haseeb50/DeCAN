import hashlib
import json
import os

import torch


def config_hash(config, dataset, method, seed):
    settings = {key: value for key, value in config.items() if key not in ("paths", "runs")}
    identity = {"config": settings, "dataset": dataset, "method": method, "seed": seed}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def atomic_save(value, path):
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as file:
        torch.save(value, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(item, device) for item in value)
    return value
