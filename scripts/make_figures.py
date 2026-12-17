import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from decan.config import load_config, setting_name
from decan.data.datasets import DATASETS
from decan.methods import LABELS

DECAN_COLOR = "#1F4E9C"
WIDTH_STYLE = ("#E69F00", "#7A5500")
SPARSE_STYLE = ("#CC79A7", "#7A3B5E")
NORM_STYLE = ("#009E73", "#005A41")
CURVE_STYLES = {
    "decan": (DECAN_COLOR, "-"),
    "decan_no_consensus": ("#5A5A5A", "--"),
    "heterofl": ("#9A9A9A", "-."),
    "dispfl": ("#9A9A9A", ":"),
}
MARKERS = {
    "decan": ("*", DECAN_COLOR, DECAN_COLOR),
    "decan_no_consensus": ("o", "#8C8C8C", "#333333"),
    "dense": ("o", "white", "black"),
    "heterofl": ("s", *WIDTH_STYLE),
    "fedrolex": ("D", *WIDTH_STYLE),
    "fjord": ("p", *WIDTH_STYLE),
    "fiarse": ("h", *WIDTH_STYLE),
    "dispfl": ("X", *SPARSE_STYLE),
    "fedbn": ("^", *NORM_STYLE),
    "groupnorm": ("v", *NORM_STYLE),
}
CURVE_SIZE = (2.3, 2.15)
TRADEOFF_SIZE = (2.3, 2.55)


def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.dpi": 400,
    })


def run_files(setting_dir, method, name):
    files = sorted(setting_dir.glob(f"{method}/seed*/{name}"))
    if not files:
        raise SystemExit(f"no {name} for {method} under {setting_dir}")
    return files


def plot_curves(setting_dir, path):
    fig, ax = plt.subplots(figsize=CURVE_SIZE, constrained_layout=True)
    for method, (color, linestyle) in reversed(CURVE_STYLES.items()):
        frames = [
            pd.read_csv(file).set_index("round")["test_f1"].dropna() * 100
            for file in run_files(setting_dir, method, "round_metrics.csv")
        ]
        scores = pd.concat(frames, axis=1)
        mean, std = scores.mean(axis=1), scores.std(axis=1, ddof=1).fillna(0)
        highlighted = method == "decan"
        ax.fill_between(scores.index, mean - std, mean + std, color=color, alpha=0.15 if highlighted else 0.10, lw=0)
        ax.plot(scores.index, mean, color=color, ls=linestyle, lw=1.4 if highlighted else 0.9,
                label=LABELS[method], zorder=3 if highlighted else 2)
    ax.set_xlabel("Round")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.margins(x=0.02, y=0.04)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside lower center", ncol=2, handlelength=2.2,
               columnspacing=0.8, borderaxespad=0.1)
    fig.savefig(path)
    plt.close(fig)


def plot_tradeoff(setting_dir, path):
    fig, ax = plt.subplots(figsize=TRADEOFF_SIZE, constrained_layout=True)
    for method, (marker, face, edge) in MARKERS.items():
        records = [json.loads(file.read_text()) for file in run_files(setting_dir, method, "metrics.json")]
        f1 = 100 * np.mean([record["q"]["0"]["test_f1"] for record in records])
        communication = np.mean([record["total_comm_mb_per_round"] for record in records])
        highlighted = method == "decan"
        ax.scatter(communication, f1, marker=marker, s=90 if highlighted else 26, fc=face, ec=edge, lw=0.6,
                   zorder=4 if highlighted else 3, label=LABELS[method])
    ax.set_xlabel("Communication per round (MB)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.margins(0.10)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, handletextpad=0.2,
               columnspacing=0.6, borderaxespad=0.1)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot convergence curves and the communication trade-off.")
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--results-dir", help="results directory (default: paths.results)")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument("--only", choices=["curves", "tradeoff"])
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(args.results_dir or config["paths"]["results"]) / config["experiment"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    set_style()
    for dataset in DATASETS:
        setting_dir = root / dataset / setting_name(config, {})
        if args.only != "tradeoff":
            plot_curves(setting_dir, output_dir / f"curves_{dataset}.pdf")
        if args.only != "curves":
            plot_tradeoff(setting_dir, output_dir / f"tradeoff_{dataset}.pdf")
    print(f"figures written to {output_dir}")


if __name__ == "__main__":
    main()
