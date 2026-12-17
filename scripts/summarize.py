import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from decan.methods import LABELS

REPORTED_Q = ("0",)


def mean_std(values, scale=1.0):
    values = np.asarray([value for value in values if value is not None], float) * scale
    if len(values) == 0:
        return np.nan, np.nan
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def load_runs(setting_dir):
    runs = {}
    for method in LABELS:
        records = [json.loads(path.read_text()) for path in sorted(setting_dir.glob(f"{method}/seed*/metrics.json"))]
        if records:
            runs[method] = records
    return runs


def accuracy_table(runs):
    rows = []
    for method, records in runs.items():
        row = {"method": LABELS[method], "num_seeds": len(records)}
        for q in REPORTED_Q:
            for metric in ("test_f1", "test_acc", "test_worst_f1", "test_local_acc"):
                mean, std = mean_std([record["q"][q][metric] for record in records], 100)
                row[f"{metric}_q{q}_mean"], row[f"{metric}_q{q}_std"] = mean, std
        rows.append(row)
    return pd.DataFrame(rows)


def tier_table(runs):
    rows = []
    for method, records in runs.items():
        for tier in records[0]["stored_params_tier"]:
            row = {"method": LABELS[method], "tier": tier}
            for q in REPORTED_Q:
                mean, std = mean_std([record["q"][q][f"test_f1_tier_{tier}"] for record in records], 100)
                row[f"test_f1_q{q}_mean"], row[f"test_f1_q{q}_std"] = mean, std
                row[f"mflops_q{q}"] = mean_std([record["q"][q][f"flops_tier_{tier}"] for record in records], 1e-6)[0]
            row["stored_params"] = mean_std([record["stored_params_tier"][tier] for record in records])[0]
            rows.append(row)
    return pd.DataFrame(rows)


def efficiency_table(runs):
    rows = []
    for method, records in runs.items():
        row = {"method": LABELS[method]}
        for q in REPORTED_Q:
            row[f"mflops_q{q}"] = mean_std([record["q"][q]["flops_realized"] for record in records], 1e-6)[0]
        row["stored_params"] = mean_std([record["stored_params"] for record in records])[0]
        for name in ("model_mb", "comm_mb_per_round", "statistics_comm_mb_per_round", "total_comm_mb_per_round",
                     "train_gflops_per_round", "time_s_per_round"):
            row[name] = mean_std([record[name] for record in records])[0]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Write accuracy, tier and efficiency tables of an experiment.")
    parser.add_argument("experiment", help="experiment name, for example main")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    root = Path(args.results_dir) / args.experiment
    setting_dirs = sorted(path for path in root.glob("*/*") if path.is_dir())
    if not setting_dirs:
        raise SystemExit(f"no results under {root}")
    for setting_dir in setting_dirs:
        runs = load_runs(setting_dir)
        if not runs:
            continue
        tables = {"accuracy": accuracy_table(runs), "tiers": tier_table(runs), "efficiency": efficiency_table(runs)}
        for name, table in tables.items():
            table.to_csv(setting_dir / f"table_{name}.csv", index=False)
        print(setting_dir)
        print(tables["accuracy"][["method", "num_seeds", "test_f1_q0_mean", "test_f1_q0_std"]].to_string(index=False))


if __name__ == "__main__":
    main()
