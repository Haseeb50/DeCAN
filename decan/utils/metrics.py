import numpy as np
from sklearn.metrics import f1_score


def macro_f1(labels, predictions, num_classes):
    return float(
        f1_score(labels, predictions, labels=list(range(num_classes)), average="macro", zero_division=0)
    )


def local_accuracy(labels, predictions, class_distribution):
    accuracies, weights = [], []
    for label, weight in enumerate(class_distribution):
        selected = labels == label
        if selected.any():
            accuracies.append((predictions[selected] == label).mean())
            weights.append(weight)
    weights = np.asarray(weights)
    if weights.sum() <= 0:
        return float("nan")
    return float(np.dot(accuracies, weights / weights.sum()))


def summarize_nodes(results, budgets, tiers):
    f1 = np.array([result["f1"] for result in results])
    flops = np.array([result["flops"] for result in results])
    summary = {
        "test_f1": float(f1.mean()),
        "test_acc": float(np.mean([result["acc"] for result in results])),
        "test_local_acc": float(np.nanmean([result["local_acc"] for result in results])),
        "test_worst_f1": float(f1.min()),
        "flops_realized": float(flops.mean()),
        "unobserved_fraction": float(np.mean([result["unobserved_fraction"] for result in results])),
    }
    for tier in tiers:
        selected = [j for j, budget in enumerate(budgets) if budget == tier]
        summary[f"test_f1_tier_{tier:g}"] = float(f1[selected].mean()) if selected else float("nan")
        summary[f"flops_tier_{tier:g}"] = float(flops[selected].mean()) if selected else float("nan")
    return summary
