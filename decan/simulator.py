import math
import time
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from decan.config import resolve_paths
from decan.data.missing import make_availability_masks
from decan.data.partition import make_partition
from decan.data.preprocessing import load_processed
from decan.graph.gossip import masked_mix, mix
from decan.graph.topology import make_topology, metropolis_hastings_weights
from decan.models.architecture import Architecture
from decan.models.cnn import encode, forward, init_params, probe_logits
from decan.models.slicing import channel_counts, encoder_element_masks
from decan.utils.checkpoint import atomic_save, config_hash, to_device
from decan.utils.cost import BudgetError, floats_to_mb, stored_params, uniform_flops
from decan.utils.logging import append_rows, environment_info, truncate_rows, write_json
from decan.utils.metrics import local_accuracy, macro_f1, summarize_nodes
from decan.utils.seeding import NodeGenerators, seed_everything

RECALIBRATION_BATCH = 128
EVALUATION_BATCH = 1024
MAX_CACHED_MASKS = 4000
COST_COLUMNS = [
    "flops_realized", "stored_params", "comm_mb", "statistics_comm_mb", "total_comm_mb", "train_gflops",
    "mean_alpha",
]


@dataclass
class Node:
    id: int
    modalities: list
    budget: float
    train: torch.Tensor
    val: torch.Tensor
    class_distribution: np.ndarray
    recalibration: torch.Tensor


def nonempty_subsets(modalities):
    subsets = [tuple(modalities)]
    for size in range(len(modalities) - 1, 0, -1):
        subsets += combinations(modalities, size)
    return subsets


def mean_or_none(values):
    return None if any(value is None for value in values) else float(np.mean(values))


class Simulator:
    def __init__(self, config, dataset, method, seed, run_dir, device, logger):
        self.config, self.dataset, self.method, self.seed = config, dataset, method, int(seed)
        self.run_dir, self.device, self.logger = run_dir, torch.device(device), logger
        self.num_rounds = config["train"]["rounds"]
        self.tiers = config["budgets"]["tiers"]

        paths = resolve_paths(config)
        data = load_processed(paths, dataset)
        self.arch = Architecture.from_config(config, data["meta"], norm=method.norm)
        self.full_flops = uniform_flops(self.arch, self.arch.modalities, 1.0)
        partition = make_partition(config, paths, dataset, data)
        self.num_nodes = partition["num_nodes"]
        weights = metropolis_hastings_weights(make_topology(config, paths, partition))
        self.degrees = (weights > 0).sum(1) - 1

        self.inputs = {
            modality: torch.from_numpy(np.array(values, dtype=np.float32)).to(self.device)
            for modality, values in data["inputs"].items()
        }
        self.labels = torch.from_numpy(data["labels"]).to(self.device)
        self.val_idx = torch.tensor(data["split"]["val"], device=self.device)
        self.test_idx = torch.tensor(data["split"]["test"], device=self.device)
        self.val_labels = data["labels"][data["split"]["val"]]
        self.test_labels = data["labels"][data["split"]["test"]]
        self.availability = make_availability_masks(
            len(self.test_labels), len(self.arch.modalities), config["eval"]["q_levels"],
            config["eval"]["mask_seed"],
        )
        self.nodes = [self._build_node(entry) for entry in partition["nodes"]]

        initial = init_params(self.arch, self.seed)
        self.storage = self._choose_storage(initial)
        self.params = {
            name: tensor.to(self.storage).unsqueeze(0).repeat(self.num_nodes, *([1] * tensor.dim())).contiguous()
            for name, tensor in initial.items()
        }
        self.mixing_weights = torch.tensor(weights, dtype=torch.float32, device=self.storage)
        self.masked_names = {name for name in self.params if name.startswith("encoder.")}
        self.masked_names |= set(method.masked_head_params())
        self.trained_masks = None
        self.round = 0
        self.history = []
        self.stats_cache = [{} for _ in range(self.num_nodes)]
        self.plan_cache = [{} for _ in range(self.num_nodes)]
        self.mask_cache = {}

        self.generators = NodeGenerators(self.seed, self.num_nodes)
        seed_everything(self.seed)
        method.setup(self)
        for i in range(self.num_nodes):
            method.init_node(self, i)
        self._check_smallest_width()

    def _build_node(self, entry):
        counts = np.asarray(entry["class_counts"], dtype=np.float64)
        order = np.random.default_rng([10_007, entry["id"]]).permutation(np.asarray(entry["train"]))
        recalibration = np.sort(order[:self.config["train"]["bn_recalibration_samples"]])
        return Node(
            id=entry["id"],
            modalities=list(entry["modalities"]),
            budget=float(entry["budget"]),
            train=torch.tensor(entry["train"], dtype=torch.long, device=self.device),
            val=torch.tensor(entry["val"], dtype=torch.long, device=self.device),
            class_distribution=counts / counts.sum(),
            recalibration=torch.tensor(recalibration, device=self.device),
        )

    def _choose_storage(self, params):
        if self.device.type != "cuda":
            return self.device
        required = sum(tensor.numel() for tensor in params.values()) * 4 * self.num_nodes * 3
        free, _ = torch.cuda.mem_get_info(self.device)
        return torch.device("cpu") if required > 0.5 * free else self.device

    def _check_smallest_width(self):
        for node in self.nodes:
            flops = uniform_flops(self.arch, node.modalities, min(self.arch.ladder))
            if flops > node.budget * self.full_flops + 1e-6:
                raise BudgetError(f"node {node.id}: the smallest width exceeds the budget {node.budget}")

    def budget_flops(self, i):
        return self.nodes[i].budget * self.full_flops

    def check_budget(self, i, plan):
        if not self.method.enforces_budget:
            return
        flops = self.method.plan_cost(self, i, plan)
        if flops > self.budget_flops(i) * (1 + 1e-9):
            raise BudgetError(
                f"{self.method.key}, node {i}, round {self.round}: {flops:.0f} FLOPs exceed the budget "
                f"of {self.budget_flops(i):.0f}"
            )

    def node_params(self, i):
        return {name: tensor[i].to(self.device) for name, tensor in self.params.items()}

    def batch_inputs(self, modalities, indices):
        return {modality: self.inputs[modality][indices] for modality in modalities}

    def invalidate(self, i=None):
        for j in range(self.num_nodes) if i is None else [i]:
            self.stats_cache[j].clear()
            self.plan_cache[j].clear()

    def local_bn_stats(self, i, modality, specs, params):
        stats = [
            (torch.zeros(count, device=self.device), torch.ones(count, device=self.device))
            for count in channel_counts(specs)
        ]
        with torch.no_grad():
            for step, batch in enumerate(self.nodes[i].recalibration.split(RECALIBRATION_BATCH), start=1):
                update = [(mean, var, 1.0 / step) for mean, var in stats]
                encode(
                    params, self.arch, modality, self.inputs[modality][batch], specs, stats_update=update,
                    weight_mask=self.method.weight_mask(i),
                )
        return stats

    def bn_stats(self, i, modality, specs, params):
        cache, key = self.stats_cache[i], (modality, specs)
        if key not in cache:
            stats = self.method.normalization_stats(self, i, modality, specs)
            cache[key] = self.local_bn_stats(i, modality, specs, params) if stats is None else stats
        return cache[key]

    def plan_stats(self, i, plan, params):
        if self.arch.norm == "group":
            return None
        return {modality: self.bn_stats(i, modality, specs, params) for modality, specs in plan.items()}

    def deploy(self, i, observed):
        cache = self.plan_cache[i]
        if observed not in cache:
            plan = self.method.deployment_plan(self, i, observed)
            self.check_budget(i, plan)
            cache[observed] = plan
        return cache[observed]

    def element_masks(self, modality, specs):
        key = (modality, specs)
        if key not in self.mask_cache:
            if len(self.mask_cache) > MAX_CACHED_MASKS:
                self.mask_cache.clear()
            masks = encoder_element_masks(self.arch, modality, specs, self.device)
            self.mask_cache[key] = {name: mask.float().contiguous() for name, mask in masks.items()}
        return self.mask_cache[key]

    @torch.no_grad()
    def gossip(self):
        for name, values in self.params.items():
            if self.method.is_local_param(name):
                continue
            if name in self.masked_names and self.trained_masks is not None:
                values.copy_(masked_mix(self.mixing_weights, values, self.trained_masks[name]))
            else:
                values.copy_(mix(self.mixing_weights, values))

    def sample_modalities(self, i):
        rng, rate = self.generators.modality_dropout[i], self.config["train"]["modality_dropout"]
        while True:
            kept = [modality for modality in self.nodes[i].modalities if rng.random() >= rate]
            if kept:
                return kept

    def learning_rate(self):
        initial = float(self.config["datasets"][self.dataset]["lr0"])
        minimum = initial * self.config["train"]["lr_min_ratio"]
        if self.num_rounds <= 1:
            return initial
        progress = (self.round - 1) / (self.num_rounds - 1)
        return minimum + 0.5 * (initial - minimum) * (1 + math.cos(math.pi * progress))

    def train_node(self, i, learning_rate):
        settings, node = self.config["train"], self.nodes[i]
        params = {
            name: tensor[i].detach().to(self.device).clone().requires_grad_(True)
            for name, tensor in self.params.items()
        }
        optimizer = torch.optim.SGD(
            list(params.values()), lr=learning_rate, momentum=settings["momentum"], weight_decay=0.0
        )
        weight_mask = self.method.weight_mask(i)
        used = set()
        total_loss, steps, skipped, flops = 0.0, 0, 0, 0.0
        for _ in range(settings["local_epochs"]):
            order = torch.randperm(len(node.train), generator=self.generators.shuffle[i]).to(self.device)
            for positions in order.split(settings["batch_size"]):
                batch = node.train[positions]
                modalities = self.sample_modalities(i)
                plan = self.method.training_plan(self, i, modalities)
                self.check_budget(i, plan)
                labels = self.labels[batch]
                logits, embeddings = forward(
                    params, self.arch, self.batch_inputs(modalities, batch), plan, train=True,
                    weight_mask=weight_mask,
                )
                loss = F.cross_entropy(logits, labels)
                for modality in modalities:
                    logits = probe_logits(params, modality, embeddings[modality].detach())
                    loss = loss + F.cross_entropy(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                active = {name: param for name, param in params.items() if param.grad is not None}
                if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in active.values()):
                    skipped += 1
                    continue
                torch.nn.utils.clip_grad_norm_(list(active.values()), settings["grad_clip"])
                used.update(plan.items())
                self.add_weight_decay(active, plan, weight_mask, settings["weight_decay"])
                optimizer.step()
                total_loss += float(loss.detach())
                steps += 1
                flops += 3 * self.method.plan_cost(self, i, plan) * len(batch)
        with torch.no_grad():
            for name, param in params.items():
                self.params[name][i].copy_(param.detach().to(self.storage))
        return {
            "loss": total_loss / max(1, steps),
            "skipped": skipped,
            "gflops": flops / 1e9,
            "masks": self.union_masks(used, weight_mask),
        }

    def add_weight_decay(self, active, plan, weight_mask, weight_decay):
        step_masks = {}
        for modality, specs in plan.items():
            step_masks.update(self.element_masks(modality, specs))
        for name, param in active.items():
            if name not in self.masked_names:
                param.grad.add_(param.detach(), alpha=weight_decay)
                continue
            mask = step_masks.get(name)
            if mask is None:
                mask = weight_mask[name]
            elif weight_mask is not None and name in weight_mask:
                mask = mask * weight_mask[name]
            param.grad.addcmul_(param.detach(), mask, value=weight_decay)

    def union_masks(self, used, weight_mask):
        union = {}
        for modality, specs in used:
            for name, mask in self.element_masks(modality, specs).items():
                union[name] = mask if name not in union else torch.maximum(union[name], mask)
        if weight_mask is not None:
            for name in union:
                if name in weight_mask:
                    union[name] = union[name] * weight_mask[name]
            for name in self.method.masked_head_params():
                union[name] = weight_mask[name]
        return union

    @torch.no_grad()
    def predict(self, i, plan, indices, params):
        stats = self.plan_stats(i, plan, params)
        weight_mask = self.method.weight_mask(i)
        predictions = []
        for batch in indices.split(EVALUATION_BATCH):
            logits, _ = forward(
                params, self.arch, self.batch_inputs(plan, batch), plan, stats=stats, weight_mask=weight_mask
            )
            predictions.append(logits.argmax(1))
        return torch.cat(predictions)

    def evaluate_node(self, i, indices, labels, available=None):
        node, modalities = self.nodes[i], self.arch.modalities
        params = self.node_params(i)
        observed = np.tile([modality in node.modalities for modality in modalities], (len(indices), 1))
        if available is not None:
            observed &= available
        predictions = np.empty(len(indices), np.int64)
        flops, num_unobserved = 0.0, 0
        for pattern in np.unique(observed, axis=0):
            rows = np.flatnonzero((observed == pattern).all(1))
            subset = tuple(modality for modality, present in zip(modalities, pattern) if present)
            if not subset:
                predictions[rows] = int(np.argmax(node.class_distribution))
                num_unobserved += len(rows)
                continue
            plan = self.deploy(i, subset)
            selected = indices[torch.tensor(rows, device=self.device)]
            predictions[rows] = self.predict(i, plan, selected, params).cpu().numpy()
            flops += self.method.plan_cost(self, i, plan) * len(rows)
        return {
            "f1": macro_f1(labels, predictions, self.arch.num_classes),
            "acc": float((predictions == labels).mean()),
            "local_acc": local_accuracy(labels, predictions, node.class_distribution),
            "flops": flops / len(indices),
            "unobserved_fraction": num_unobserved / len(indices),
        }

    def evaluate_test(self, available=None):
        return [
            self.evaluate_node(i, self.test_idx, self.test_labels, available) for i in range(self.num_nodes)
        ]

    def node_stored_params(self, i):
        plans = [self.deploy(i, subset) for subset in nonempty_subsets(self.nodes[i].modalities)]
        return stored_params(self.arch, plans, self.method.weight_mask(i))

    def train_round(self):
        if self.round > 1:
            self.gossip()
        self.invalidate()
        learning_rate = self.learning_rate()
        trained_masks = {
            name: torch.zeros_like(self.params[name], dtype=torch.bool) for name in self.masked_names
        }
        sent_names = [name for name in self.params if not self.method.is_local_param(name)]
        num_unmasked = sum(self.params[name][0].numel() for name in sent_names if name not in self.masked_names)
        records = []
        for i in range(self.num_nodes):
            result = self.train_node(i, learning_rate)
            for name, mask in result["masks"].items():
                trained_masks[name][i] = mask.to(self.storage) > 0
            trained = sum(int(trained_masks[name][i].sum()) for name in sent_names if name in self.masked_names)
            records.append({
                "train_loss": result["loss"],
                "skipped_steps": result["skipped"],
                "train_gflops": result["gflops"],
                "comm_mb": floats_to_mb((trained + num_unmasked) * int(self.degrees[i])),
            })
        self.trained_masks = trained_masks
        self.invalidate()
        extra = self.method.after_local_training(self)
        statistics_floats = extra.get("node_statistics_floats", [0] * self.num_nodes)
        for record, num_floats in zip(records, statistics_floats):
            known = num_floats is not None
            record["statistics_comm_mb"] = floats_to_mb(num_floats) if known else None
            record["total_comm_mb"] = record["comm_mb"] + record["statistics_comm_mb"] if known else None
        return records, extra.get("mean_alpha")

    def evaluate_round(self, records, mean_alpha, start_time):
        val = [self.evaluate_node(i, self.val_idx, self.val_labels) for i in range(self.num_nodes)]
        test = self.evaluate_test()
        stored = [self.node_stored_params(i) for i in range(self.num_nodes)]
        elapsed = round(time.time() - start_time, 3)
        row = {
            "round": self.round,
            "time_s": elapsed,
            "train_loss": mean_or_none([record["train_loss"] for record in records]),
            "skipped_steps": sum(record["skipped_steps"] for record in records),
            "val_f1": float(np.mean([result["f1"] for result in val])),
            "val_acc": float(np.mean([result["acc"] for result in val])),
            **summarize_nodes(test, [node.budget for node in self.nodes], self.tiers),
            "stored_params": float(np.mean(stored)),
            "mean_alpha": mean_alpha,
        }
        for name in ("comm_mb", "statistics_comm_mb", "total_comm_mb", "train_gflops"):
            row[name] = mean_or_none([record[name] for record in records])
        node_rows = [
            {
                "round": self.round,
                "node": i,
                "tier": f"{node.budget:g}",
                "modalities": "+".join(node.modalities),
                "val_f1": val[i]["f1"],
                "val_acc": val[i]["acc"],
                "test_f1": test[i]["f1"],
                "test_acc": test[i]["acc"],
                "test_local_acc": test[i]["local_acc"],
                "flops_realized": test[i]["flops"],
                "stored_params": stored[i],
                **records[i],
            }
            for i, node in enumerate(self.nodes)
        ]
        metric_columns = ["val_f1", "val_acc", "test_f1", "test_acc", "test_local_acc"]
        round_columns = ["round", "time_s", "train_loss", "skipped_steps"] + metric_columns + ["test_worst_f1"]
        round_columns += [f"test_f1_tier_{tier:g}" for tier in self.tiers] + COST_COLUMNS
        node_columns = ["round", "node", "tier", "modalities", "train_loss", "skipped_steps"] + metric_columns
        append_rows(self.run_dir / "round_metrics.csv", round_columns, [row])
        append_rows(self.run_dir / "node_round_metrics.csv", node_columns + COST_COLUMNS[:-1], node_rows)
        self.history.append(row)
        loss = "n/a" if row["train_loss"] is None else f"{row['train_loss']:.4f}"
        self.logger.info(
            f"round {self.round:3d} loss {loss} val_f1 {row['val_f1']:.4f} "
            f"test_f1 {row['test_f1']:.4f} time {elapsed:.1f}s"
        )

    def run(self, resume=False):
        if resume:
            self.load_checkpoint()
            for name in ("round_metrics.csv", "node_round_metrics.csv"):
                truncate_rows(self.run_dir / name, self.round)
            self.logger.info(f"resumed after round {self.round}")
        if self.method.trains:
            while self.round < self.num_rounds:
                self.round += 1
                start_time = time.time()
                records, mean_alpha = self.train_round()
                self.evaluate_round(records, mean_alpha, start_time)
                self.save_checkpoint()
        else:
            self.round = self.num_rounds
            names = ("skipped_steps", "train_gflops", "comm_mb", "statistics_comm_mb", "total_comm_mb")
            records = [{"train_loss": None, **dict.fromkeys(names, 0)} for _ in self.nodes]
            self.evaluate_round(records, None, time.time())
        return self.write_results()

    def write_results(self):
        budgets = [node.budget for node in self.nodes]
        by_q, rows = {}, []
        for q, available in self.availability.items():
            results = self.evaluate_test(available)
            by_q[f"{q:g}"] = summarize_nodes(results, budgets, self.tiers)
            for i, (node, result) in enumerate(zip(self.nodes, results)):
                rows.append({
                    "node": i, "tier": f"{node.budget:g}", "modalities": "+".join(node.modalities), "q": q, **result
                })
        (self.run_dir / "sensor_dropout.csv").unlink(missing_ok=True)
        append_rows(self.run_dir / "sensor_dropout.csv", list(rows[0]), rows)
        stored = np.array([self.node_stored_params(i) for i in range(self.num_nodes)])
        metrics = {
            "method": self.method.key,
            "dataset": self.dataset,
            "seed": self.seed,
            "rounds": self.num_rounds,
            "q": by_q,
            "stored_params": float(stored.mean()),
            "model_mb": floats_to_mb(float(stored.mean())),
            "stored_params_tier": {
                f"{tier:g}": float(stored[[budget == tier for budget in budgets]].mean())
                for tier in self.tiers
                if tier in budgets
            },
            "skipped_steps": sum(row["skipped_steps"] for row in self.history),
            "full_flops": self.full_flops,
            "environment": environment_info(),
            "config_hash": self.config_hash(),
        }
        for name in ("comm_mb", "statistics_comm_mb", "total_comm_mb", "train_gflops", "time_s"):
            metrics[f"{name}_per_round"] = mean_or_none([row[name] for row in self.history])
        if self.method.saves_models:
            model_dir = self.run_dir / "models"
            model_dir.mkdir(exist_ok=True)
            for i in range(self.num_nodes):
                params = {name: tensor[i].detach().clone().cpu() for name, tensor in self.params.items()}
                atomic_save(params, model_dir / f"node_{i}.pt")
        write_json(metrics, self.run_dir / "metrics.json", indent=1)
        (self.run_dir / "checkpoint.pt").unlink(missing_ok=True)
        self.logger.info(f"completed: test_f1 {by_q['0']['test_f1']:.4f} test_acc {by_q['0']['test_acc']:.4f}")
        return metrics

    def config_hash(self):
        return config_hash(self.config, self.dataset, self.method.key, self.seed)

    def save_checkpoint(self):
        state = {
            "round": self.round,
            "params": to_device(self.params, "cpu"),
            "trained_masks": to_device(self.trained_masks, "cpu"),
            "method": self.method.state_dict(),
            "generators": self.generators.state_dict(),
            "history": self.history,
            "config_hash": self.config_hash(),
        }
        atomic_save(state, self.run_dir / "checkpoint.pt")

    def load_checkpoint(self):
        state = torch.load(self.run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        if state["config_hash"] != self.config_hash():
            raise RuntimeError("the checkpoint was written with a different configuration; pass --overwrite")
        for name, tensor in state["params"].items():
            self.params[name].copy_(tensor.to(self.storage))
        self.trained_masks = to_device(state["trained_masks"], self.storage)
        self.method.load_state_dict(state["method"], self.device)
        self.generators.load_state_dict(state["generators"])
        self.round, self.history = state["round"], state["history"]
        self.invalidate()
