import torch
import torch.nn as nn
import torch.nn.functional as F

from decan.models.architecture import NUM_LAYERS
from decan.models.slicing import select_channels


def init_params(arch, seed):
    rng_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    params = {}

    def add_layer(name, layer):
        params[f"{name}.weight"], params[f"{name}.bias"] = layer.weight.data, layer.bias.data

    for modality in arch.modalities:
        in_channels = arch.in_channels[modality]
        for index, (out_channels, kernel) in enumerate(zip(arch.channels, arch.kernels)):
            add_layer(f"encoder.{modality}.conv{index}", nn.Conv1d(in_channels, out_channels, kernel))
            params[f"encoder.{modality}.norm{index}.weight"] = torch.ones(out_channels)
            params[f"encoder.{modality}.norm{index}.bias"] = torch.zeros(out_channels)
            in_channels = out_channels
        add_layer(f"encoder.{modality}.proj", nn.Linear(in_channels, arch.embedding_dim))
    add_layer("head.fc1", nn.Linear(arch.embedding_dim, arch.head_hidden))
    add_layer("head.fc2", nn.Linear(arch.head_hidden, arch.num_classes))
    for modality in arch.modalities:
        add_layer(f"probe.{modality}", nn.Linear(arch.embedding_dim, arch.num_classes))
    torch.random.set_rng_state(rng_state)
    return {name: tensor.detach().clone().float() for name, tensor in params.items()}


def _masked_weight(params, name, weight_mask):
    if weight_mask is not None and name in weight_mask:
        return params[name] * weight_mask[name]
    return params[name]


def encode(params, arch, modality, inputs, specs, stats=None, stats_update=None, weight_mask=None,
           activations=None, train=False):
    hidden, in_spec = inputs, None
    prefix = f"encoder.{modality}"
    for layer in range(NUM_LAYERS):
        out_spec = specs[layer]
        weight = _masked_weight(params, f"{prefix}.conv{layer}.weight", weight_mask)
        weight = select_channels(select_channels(weight, out_spec, 0), in_spec, 1)
        bias = select_channels(params[f"{prefix}.conv{layer}.bias"], out_spec, 0)
        hidden = F.conv1d(hidden, weight, bias, padding=arch.kernels[layer] // 2)
        scale = select_channels(params[f"{prefix}.norm{layer}.weight"], out_spec, 0)
        shift = select_channels(params[f"{prefix}.norm{layer}.bias"], out_spec, 0)
        if arch.norm == "group":
            hidden = F.group_norm(hidden, 1, scale, shift)
        elif stats_update is not None:
            mean, var, momentum = stats_update[layer]
            hidden = F.batch_norm(hidden, mean, var, scale, shift, training=True, momentum=momentum)
        elif stats is not None:
            mean, var = stats[layer]
            hidden = F.batch_norm(hidden, mean, var, scale, shift, training=False)
        elif train:
            hidden = F.batch_norm(hidden, None, None, scale, shift, training=True)
        else:
            raise RuntimeError("evaluation requires batch normalization statistics")
        hidden = F.relu(hidden)
        if activations is not None:
            hidden.retain_grad()
            activations[layer] = hidden
        hidden = F.max_pool1d(hidden, 2) if layer < NUM_LAYERS - 1 else hidden.mean(-1)
        in_spec = out_spec
    weight = select_channels(_masked_weight(params, f"{prefix}.proj.weight", weight_mask), in_spec, 1)
    return F.linear(hidden, weight, params[f"{prefix}.proj.bias"])


def classify(params, arch, embedding, train=False, weight_mask=None):
    hidden = F.linear(embedding, _masked_weight(params, "head.fc1.weight", weight_mask), params["head.fc1.bias"])
    hidden = F.dropout(F.relu(hidden), arch.dropout, training=train)
    return F.linear(hidden, _masked_weight(params, "head.fc2.weight", weight_mask), params["head.fc2.bias"])


def forward(params, arch, inputs, plan, stats=None, train=False, weight_mask=None, activations=None):
    embeddings = {}
    for modality in arch.modalities:
        if modality not in plan:
            continue
        embeddings[modality] = encode(
            params, arch, modality, inputs[modality], plan[modality],
            stats=None if stats is None else stats[modality],
            weight_mask=weight_mask,
            activations=None if activations is None else activations.setdefault(modality, {}),
            train=train,
        )
    if not embeddings:
        raise ValueError("forward requires at least one modality")
    fused = torch.stack(list(embeddings.values()), 0).mean(0)
    return classify(params, arch, fused, train, weight_mask), embeddings


def probe_logits(params, modality, embedding):
    return F.linear(embedding, params[f"probe.{modality}.weight"], params[f"probe.{modality}.bias"])
