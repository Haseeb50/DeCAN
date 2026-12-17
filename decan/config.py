import copy
from pathlib import Path

import yaml

SETTING_KEYS = {
    "num_nodes": ("network", "num_nodes"),
    "eta": ("network", "eta"),
    "topology": ("network", "topology"),
    "rho": ("budgets", "rho"),
}
OVERRIDE_GROUPS = ("network", "budgets", "model", "train", "decan", "dispfl")


def merge(base, update):
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path):
    path = Path(path)
    with open(path) as file:
        config = yaml.safe_load(file)
    base = config.pop("base", None)
    if base is not None:
        config = merge(load_config(path.parent / base), config)
    return config


def resolve_paths(config):
    data = Path(config["paths"]["data"])
    return {
        "raw": data / "raw",
        "processed": data / "processed",
        "partitions": data / "partitions",
        "results": Path(config["paths"]["results"]),
    }


def format_value(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:g}"
    return str(value)


def parse_overrides(items):
    overrides = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator:
            raise SystemExit(f"--set expects key=value, got '{item}'")
        overrides[key] = yaml.safe_load(value)
    return overrides


def apply_overrides(config, dataset, overrides):
    config = copy.deepcopy(config)
    for key, value in overrides.items():
        if key in SETTING_KEYS:
            group, name = SETTING_KEYS[key]
            config[group][name] = value
        elif key == "lr0":
            config["datasets"][dataset]["lr0"] = float(value)
        else:
            group, _, name = key.partition(".")
            if group not in OVERRIDE_GROUPS or name not in config[group]:
                raise SystemExit(
                    f"unknown key '{key}'; use {', '.join(SETTING_KEYS)}, lr0 or "
                    f"<group>.<key> with group in {', '.join(OVERRIDE_GROUPS)}"
                )
            config[group][name] = value
    return config


def setting_name(config, overrides):
    network, budgets = config["network"], config["budgets"]
    tiers = "-".join(format_value(float(tier)) for tier in budgets["tiers"])
    name = (
        f"N{network['num_nodes']}_eta{format_value(float(network['eta']))}_{network['topology']}"
        f"_T{tiers}_rho{format_value(float(budgets['rho']))}"
    )
    for key in sorted(key for key in overrides if key not in SETTING_KEYS):
        name += f"_{key}{format_value(overrides[key])}"
    return name


def run_directory(config, dataset, method, seed, overrides):
    return (
        resolve_paths(config)["results"]
        / config["experiment"]
        / dataset
        / setting_name(config, overrides)
        / method
        / f"seed{seed}"
    )
