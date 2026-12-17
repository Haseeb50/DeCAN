import math

import numpy as np
import torch
import torch.nn.functional as F

from decan.methods.base import Method
from decan.models.architecture import NUM_LAYERS
from decan.models.cnn import forward
from decan.utils.checkpoint import to_device
from decan.utils.cost import plan_flops

HEAD_WEIGHTS = ("head.fc1.weight", "head.fc2.weight")


class DisPFL(Method):
    key = "dispfl"

    def setup(self, sim):
        self.masks = [None] * sim.num_nodes
        self.densities = [node.budget for node in sim.nodes]

    def sparse_names(self, modalities):
        layers = [f"conv{layer}" for layer in range(NUM_LAYERS)] + ["proj"]
        return [f"encoder.{m}.{layer}.weight" for m in modalities for layer in layers] + list(HEAD_WEIGHTS)

    def init_node(self, sim, i):
        rng = np.random.default_rng([sim.seed, i, 77])
        self.masks[i] = {}
        for name in self.sparse_names(sim.arch.modalities):
            weight = sim.params[name][i]
            size = weight.numel()
            kept = max(1, int(round(self.densities[i] * size)))
            mask = np.zeros(size, np.float32)
            mask[rng.choice(size, kept, replace=False)] = 1.0
            self.masks[i][name] = torch.from_numpy(mask).view_as(weight).to(sim.device)
            weight.mul_(self.masks[i][name].to(sim.storage))

    def weight_mask(self, i):
        return self.masks[i]

    def masked_head_params(self):
        return HEAD_WEIGHTS

    def plan_cost(self, sim, i, plan):
        return self.densities[i] * plan_flops(sim.arch, plan)

    def training_plan(self, sim, i, modalities):
        return sim.arch.uniform_plan(modalities, 1.0)

    def deployment_plan(self, sim, i, observed):
        return sim.arch.uniform_plan(observed, 1.0)

    def after_local_training(self, sim):
        initial_rate = self.config["dispfl"]["initial_prune_rate"]
        rate = initial_rate * 0.5 * (1 + math.cos(math.pi * (sim.round - 1) / sim.num_rounds))
        for i in range(sim.num_nodes):
            self.update_masks(sim, i, rate)
        sim.invalidate()
        return {}

    def update_masks(self, sim, i, rate):
        node = sim.nodes[i]
        names = self.sparse_names(node.modalities)
        params, masks = sim.node_params(i), self.masks[i]
        sparse = {name: (params[name] * masks[name]).detach().requires_grad_(True) for name in names}
        size = min(len(node.train), sim.config["train"]["batch_size"])
        chosen = np.sort(sim.generators.method[i].choice(len(node.train), size=size, replace=False))
        batch = node.train[torch.as_tensor(chosen, device=sim.device)]
        logits, _ = forward(
            {**params, **sparse}, sim.arch, sim.batch_inputs(node.modalities, batch),
            sim.arch.uniform_plan(node.modalities, 1.0), train=True,
        )
        F.cross_entropy(logits, sim.labels[batch]).backward()
        with torch.no_grad():
            for name in names:
                updated = self.prune_and_regrow(params[name], sparse[name].grad, masks[name], rate)
                if updated is not None:
                    sim.params[name][i].copy_((params[name] * masks[name] * updated).to(sim.storage))
                    masks[name] = updated

    @staticmethod
    def prune_and_regrow(weight, gradient, mask, rate):
        active = mask.bool()
        count = min(int(rate * int(active.sum())), int((~active).sum()))
        if count <= 0:
            return None
        magnitudes = torch.where(active, weight.abs(), torch.full_like(weight, float("inf")))
        pruned = torch.topk(magnitudes.flatten(), count, largest=False).indices
        gradients = gradient.abs().flatten()
        candidates = torch.where(active.flatten(), torch.full_like(gradients, -1.0), gradients)
        regrown = torch.topk(candidates, count).indices
        updated = mask.flatten().clone()
        updated[pruned] = 0.0
        updated[regrown] = 1.0
        return updated.view_as(mask)

    def state_dict(self):
        return {"masks": to_device(self.masks, "cpu")}

    def load_state_dict(self, state, device):
        self.masks = to_device(state["masks"], device)
