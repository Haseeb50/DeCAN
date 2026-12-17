from decan.models.architecture import NUM_LAYERS
from decan.models.slicing import channel_counts, encoder_element_masks

BYTES_PER_FLOAT = 4


class BudgetError(RuntimeError):
    pass


def encoder_macs(arch, modality, counts):
    lengths = arch.layer_lengths()
    macs, in_channels = 0, arch.in_channels[modality]
    for layer in range(NUM_LAYERS):
        macs += in_channels * counts[layer] * arch.kernels[layer] * lengths[layer]
        in_channels = counts[layer]
    return macs + in_channels * arch.embedding_dim


def head_macs(arch):
    return arch.embedding_dim * arch.head_hidden + arch.head_hidden * arch.num_classes


def plan_flops(arch, plan):
    macs = sum(encoder_macs(arch, modality, channel_counts(specs)) for modality, specs in plan.items())
    return 2 * (macs + head_macs(arch))


def uniform_flops(arch, modalities, width):
    return plan_flops(arch, arch.uniform_plan(modalities, width))


def largest_uniform_width(arch, modalities, budget):
    limit = budget * uniform_flops(arch, arch.modalities, 1.0)
    for width in arch.ladder:
        if uniform_flops(arch, modalities, width) <= limit * (1 + 1e-9):
            return width
    raise BudgetError(f"no width fits the budget {budget} for {list(modalities)}")


def head_params(arch):
    return (arch.embedding_dim + 1) * arch.head_hidden + (arch.head_hidden + 1) * arch.num_classes


def stored_params(arch, plans, weight_mask=None):
    union = {}
    for plan in plans:
        for modality, specs in plan.items():
            for name, mask in encoder_element_masks(arch, modality, specs).items():
                union[name] = mask.clone() if name not in union else union[name] | mask
    total = head_params(arch)
    for name, mask in union.items():
        if weight_mask is not None and name in weight_mask:
            mask = mask & weight_mask[name].bool().cpu()
        total += int(mask.sum())
    if weight_mask is not None:
        for name in ("head.fc1.weight", "head.fc2.weight"):
            if name in weight_mask:
                total -= int(weight_mask[name].numel() - weight_mask[name].bool().sum())
    return total


def floats_to_mb(num_floats):
    return num_floats * BYTES_PER_FLOAT / 1e6
