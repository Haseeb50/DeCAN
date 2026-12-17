from decan.methods.baselines import BASELINES
from decan.methods.decan import VARIANTS, DeCAN, DeCANNoConsensus

SIMPLE_METHODS = {method.key: method for method in BASELINES + [DeCANNoConsensus]}
METHODS = list(SIMPLE_METHODS) + list(VARIANTS)

LABELS = {
    "dense": "Dense",
    "heterofl": "HeteroFL",
    "fjord": "FjORD",
    "fedrolex": "FedRolex",
    "fiarse": "FIARSE",
    "dispfl": "DisPFL",
    "fedbn": "FedBN",
    "groupnorm": "GroupNorm",
    "sentryfuse": "SentryFuse-style",
    "decan_no_consensus": "DeCAN w/o consensus",
    "decan": "DeCAN",
    "decan_alpha0": "DeCAN (alpha = 0)",
    "decan_local_alpha": "DeCAN (local alpha)",
    "decan_oracle_avg": "DeCAN (oracle average)",
    "decan_no_tracking": "DeCAN w/o tracking",
    "decan_no_second_moment": "DeCAN w/o second moment",
    "decan_dense": "Dense + DeCAN",
    "decan_heterofl": "HeteroFL + DeCAN",
    "decan_fjord": "FjORD + DeCAN",
}


def build_method(config, key):
    if key in VARIANTS:
        return DeCAN(config, key)
    if key in SIMPLE_METHODS:
        return SIMPLE_METHODS[key](config)
    raise ValueError(f"unknown method '{key}'; choose from {', '.join(METHODS)}")
