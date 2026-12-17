import torch


def mix(weights, values):
    return torch.einsum("ij,j...->i...", weights, values)


def masked_mix(weights, values, mask):
    mask = mask.to(values.dtype)
    numerator = mix(weights, mask * values)
    denominator = mix(weights, mask)
    return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-12), values)


def masked_consensus_step(neighbor_weights, values, participation):
    received = neighbor_weights @ (participation * values)
    neighbor_mass = neighbor_weights @ participation
    return participation * ((1.0 - neighbor_mass) * values + received)
