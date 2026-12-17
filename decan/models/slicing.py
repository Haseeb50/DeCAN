import torch

from decan.models.architecture import NUM_LAYERS

MAX_CACHED_INDICES = 20000
_index_cache = {}


def _index_tensor(spec, device):
    key = (spec, str(device))
    if key not in _index_cache:
        if len(_index_cache) > MAX_CACHED_INDICES:
            _index_cache.clear()
        _index_cache[key] = torch.tensor(spec, dtype=torch.long, device=device)
    return _index_cache[key]


def select_channels(tensor, spec, dim):
    if spec is None:
        return tensor
    if isinstance(spec, int):
        return tensor.narrow(dim, 0, spec)
    return tensor.index_select(dim, _index_tensor(spec, tensor.device))


def channel_counts(specs):
    return [spec if isinstance(spec, int) else len(spec) for spec in specs]


def encoder_element_masks(arch, modality, specs, device="cpu"):
    masks = {}
    inputs = torch.ones(arch.in_channels[modality], dtype=torch.bool, device=device)
    for layer in range(NUM_LAYERS):
        total, spec = arch.channels[layer], specs[layer]
        outputs = torch.zeros(total, dtype=torch.bool, device=device)
        if isinstance(spec, int):
            outputs[:spec] = True
        else:
            outputs[_index_tensor(spec, device)] = True
        prefix = f"encoder.{modality}"
        masks[f"{prefix}.conv{layer}.weight"] = (outputs[:, None] & inputs[None, :])[:, :, None].expand(
            total, inputs.numel(), arch.kernels[layer]
        )
        masks[f"{prefix}.conv{layer}.bias"] = outputs
        masks[f"{prefix}.norm{layer}.weight"] = outputs
        masks[f"{prefix}.norm{layer}.bias"] = outputs
        inputs = outputs
    masks[f"encoder.{modality}.proj.weight"] = inputs[None, :].expand(arch.embedding_dim, inputs.numel())
    masks[f"encoder.{modality}.proj.bias"] = torch.ones(arch.embedding_dim, dtype=torch.bool, device=device)
    return masks
