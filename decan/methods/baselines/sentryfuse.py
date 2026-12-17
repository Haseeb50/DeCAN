import math

import torch
import torch.nn.functional as F

from decan.methods.base import Method
from decan.models.architecture import NUM_LAYERS
from decan.models.cnn import forward
from decan.utils.cost import BudgetError, encoder_macs, head_macs

MIN_WIDTH = 0.25
BATCH_SIZE = 256


class SentryFuse(Method):
    key = "sentryfuse"
    trains = False

    def setup(self, sim):
        source = sim.run_dir.parent.parent / "dense" / f"seed{sim.seed}" / "models"
        for i in range(sim.num_nodes):
            path = source / f"node_{i}.pt"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; run --method dense with the same seed first")
            for name, tensor in torch.load(path, map_location="cpu").items():
                sim.params[name][i].copy_(tensor.to(sim.storage))

    def channel_saliency(self, sim, i, observed):
        arch, node = sim.arch, sim.nodes[i]
        plan = arch.uniform_plan(observed, 1.0)
        params = {
            name: tensor.detach().clone().requires_grad_(not name.startswith("probe."))
            for name, tensor in sim.node_params(i).items()
        }
        stats = sim.plan_stats(i, plan, params)
        saliency = {
            (modality, layer): torch.zeros(arch.channels[layer], device=sim.device)
            for modality in observed
            for layer in range(NUM_LAYERS)
        }
        for batch in node.val.split(BATCH_SIZE):
            activations = {}
            logits, _ = forward(
                params, arch, sim.batch_inputs(observed, batch), plan, stats=stats, activations=activations
            )
            F.cross_entropy(logits, sim.labels[batch], reduction="sum").backward()
            for (modality, layer), total in saliency.items():
                activation = activations[modality][layer]
                total += (activation * activation.grad).mean(-1).abs().sum(0).detach()
        return {key: values / (values.norm() + 1e-12) for key, values in saliency.items()}

    def deployment_plan(self, sim, i, observed):
        arch = sim.arch
        saliency = self.channel_saliency(sim, i, observed)
        order = sorted(
            (float(value), modality, layer, channel)
            for (modality, layer), values in saliency.items()
            for channel, value in enumerate(values.cpu())
        )
        kept = {key: set(range(arch.channels[key[1]])) for key in saliency}
        minimum = [math.ceil(MIN_WIDTH * channels) for channels in arch.channels]
        budget = sim.budget_flops(i)

        def flops():
            macs = sum(
                encoder_macs(arch, modality, [len(kept[(modality, layer)]) for layer in range(NUM_LAYERS)])
                for modality in observed
            )
            return 2 * (macs + head_macs(arch))

        cost = flops()
        for _, modality, layer, channel in order:
            if cost <= budget:
                break
            if len(kept[(modality, layer)]) > minimum[layer]:
                kept[(modality, layer)].discard(channel)
                cost = flops()
        if cost > budget:
            raise BudgetError(f"node {i}: pruning cannot reach the budget {sim.nodes[i].budget}")
        return {
            modality: tuple(
                arch.channels[layer]
                if len(kept[(modality, layer)]) == arch.channels[layer]
                else tuple(sorted(kept[(modality, layer)]))
                for layer in range(NUM_LAYERS)
            )
            for modality in observed
        }
