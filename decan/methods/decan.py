import torch

from decan.graph.gossip import masked_consensus_step
from decan.methods.base import (
    LightweightMethod,
    UniformWidthMethod,
    lightweight_widths,
    node_widths,
    sample_ordered_width,
)
from decan.utils.checkpoint import to_device

VARIANTS = {
    "decan": {},
    "decan_alpha0": {"alpha": 0.0},
    "decan_local_alpha": {"alpha_selection": "local"},
    "decan_oracle_avg": {"averaging": "oracle"},
    "decan_no_tracking": {"averaging": "one_hop"},
    "decan_no_second_moment": {"moments": "first"},
    "decan_dense": {"backbone": "dense"},
    "decan_heterofl": {"backbone": "heterofl"},
    "decan_fjord": {"backbone": "fjord"},
}
OPTIONS = {
    "alpha_selection": ("neighbors", "local"),
    "averaging": ("tracking", "one_hop", "oracle"),
    "moments": ("both", "first"),
    "backbone": ("lightweight", "dense", "heterofl", "fjord"),
}
MIN_VARIANCE = 1e-5


class DeCANNoConsensus(LightweightMethod):
    key = "decan_no_consensus"


class DeCAN(UniformWidthMethod):
    def __init__(self, config, key="decan"):
        super().__init__(config)
        self.key = key
        settings = {**config["decan"], **VARIANTS[key]}
        for name, allowed in OPTIONS.items():
            if settings[name] not in allowed:
                raise ValueError(f"decan.{name} must be one of {allowed}")
        self.alpha_grid = list(settings["alpha_grid"])
        self.fixed_alpha = settings["alpha"]
        self.alpha_selection = settings["alpha_selection"]
        self.averaging = settings["averaging"]
        self.moments = settings["moments"]
        self.backbone = settings["backbone"]
        self.enforces_budget = self.backbone != "dense"

    def setup(self, sim):
        if self.backbone == "dense":
            self.widths = [1.0] * sim.num_nodes
        elif self.backbone == "lightweight":
            self.widths = lightweight_widths(sim)
        else:
            self.widths = node_widths(sim)
        self.alphas = [1.0 if self.fixed_alpha is None else float(self.fixed_alpha)] * sim.num_nodes
        weights = sim.mixing_weights.to(sim.device, torch.float32)
        self.neighbor_weights = weights - torch.diag(torch.diag(weights))
        self.adjacency = (self.neighbor_weights > 0).float()
        self.participation = {}
        for modality in sim.arch.modalities:
            for layer, channels in enumerate(sim.arch.channels):
                mask = torch.zeros(sim.num_nodes, channels, device=sim.device)
                for i, node in enumerate(sim.nodes):
                    if modality in node.modalities:
                        mask[i, :sim.arch.num_channels(self.widths[i], layer)] = 1.0
                self.participation[(modality, layer)] = mask
        self.local_moments = None
        self.tracked_moments = None
        self.messages = {}

    def training_plan(self, sim, i, modalities):
        if self.backbone == "fjord":
            return sim.arch.uniform_plan(modalities, sample_ordered_width(sim, i, self.widths[i]))
        return super().training_plan(sim, i, modalities)

    def after_local_training(self, sim):
        self.messages = {}
        previous_moments = self.local_moments
        self.local_moments = self.compute_local_moments(sim)
        self.tracked_moments = self.update_tracked_moments(previous_moments)
        sim.invalidate()
        if self.fixed_alpha is None:
            for i in range(sim.num_nodes):
                self.select_alpha(sim, i)
            if self.alpha_selection == "neighbors":
                self.record_candidate_exchange()
        return {
            "mean_alpha": sum(self.alphas) / len(self.alphas),
            "node_statistics_floats": self.sent_floats(),
        }

    def compute_local_moments(self, sim):
        moments = {
            key: (torch.zeros_like(mask), torch.zeros_like(mask)) for key, mask in self.participation.items()
        }
        for i, node in enumerate(sim.nodes):
            params = sim.node_params(i)
            specs = sim.arch.width_spec(self.widths[i])
            for modality in node.modalities:
                for layer, (mean, var) in enumerate(sim.local_bn_stats(i, modality, specs, params)):
                    first, second = moments[(modality, layer)]
                    first[i, :mean.numel()] = mean
                    second[i, :mean.numel()] = var + mean * mean
        return moments

    def update_tracked_moments(self, previous_moments):
        updated = {}
        for key, mask in self.participation.items():
            local = self.local_moments[key]
            if self.averaging == "oracle":
                count = mask.sum(0).clamp_min(1.0)
                updated[key] = tuple(mask * (mask * moment).sum(0) / count for moment in local)
            elif self.averaging == "one_hop":
                updated[key] = tuple(self.consensus_step("local", key, order, local[order]) for order in (0, 1))
            elif self.tracked_moments is None:
                updated[key] = tuple(moment.clone() for moment in local)
            else:
                tracked, previous = self.tracked_moments[key], previous_moments[key]
                updated[key] = tuple(
                    self.consensus_step("tracked_previous", key, order, tracked[order])
                    + mask * (local[order] - previous[order])
                    for order in (0, 1)
                )
        return updated

    def consensus_step(self, name, key, order, values):
        mask = self.participation[key]
        self.record_message(name, key, order, self.adjacency * (mask @ mask.T))
        return masked_consensus_step(self.neighbor_weights, values, mask)

    def record_message(self, name, key, order, floats):
        message = (name, key, order)
        if message in self.messages:
            floats = torch.maximum(self.messages[message], floats)
        self.messages[message] = floats

    def record_candidate_exchange(self):
        for key, mask in self.participation.items():
            floats = self.adjacency * mask.sum(1, keepdim=True)
            for order in (0, 1):
                self.record_message("local", key, order, floats)
            for order in (0, 1) if self.moments == "both" else (0,):
                self.record_message("tracked", key, order, floats)
        self.record_message("scores", None, None, self.adjacency * len(self.alpha_grid))

    def sent_floats(self):
        if self.averaging == "oracle":
            return [None] * len(self.alphas)
        return sum(self.messages.values(), torch.zeros_like(self.adjacency)).sum(1).tolist()

    def select_alpha(self, sim, i):
        scorers = [i]
        if self.alpha_selection == "neighbors":
            scorers = [j for j in range(sim.num_nodes) if j == i or self.adjacency[i, j] > 0]
        indices = torch.cat([sim.nodes[j].val for j in scorers])
        labels = sim.labels[indices].cpu().numpy()
        best_accuracy, best_alpha = None, None
        for alpha in self.alpha_grid:
            self.alphas[i] = alpha
            sim.invalidate(i)
            accuracy = sim.evaluate_node(i, indices, labels)["acc"]
            if best_accuracy is None or accuracy > best_accuracy + 1e-12:
                best_accuracy, best_alpha = accuracy, alpha
        self.alphas[i] = best_alpha
        sim.invalidate(i)

    def normalization_stats(self, sim, i, modality, specs):
        if self.local_moments is None or specs != sim.arch.width_spec(self.widths[i]):
            return None
        alpha = self.alphas[i]
        stats = []
        for layer, count in enumerate(specs):
            local_first, local_second = (m[i, :count] for m in self.local_moments[(modality, layer)])
            tracked_first, tracked_second = (m[i, :count] for m in self.tracked_moments[(modality, layer)])
            mean = alpha * local_first + (1 - alpha) * tracked_first
            if self.moments == "first":
                var = local_second - local_first * local_first
            else:
                var = alpha * local_second + (1 - alpha) * tracked_second - mean * mean
            stats.append((mean, var.clamp_min(MIN_VARIANCE)))
        return stats

    def state_dict(self):
        return {
            "local_moments": to_device(self.local_moments, "cpu"),
            "tracked_moments": to_device(self.tracked_moments, "cpu"),
            "alphas": list(self.alphas),
        }

    def load_state_dict(self, state, device):
        self.local_moments = to_device(state["local_moments"], device)
        self.tracked_moments = to_device(state["tracked_moments"], device)
        self.alphas = list(state["alphas"])
