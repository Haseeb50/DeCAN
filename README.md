# DeCAN

Code for the paper "DeCAN: Decentralized Consensus-Adaptive Normalization for Resource-Heterogeneous Multimodal Learning on IoT Devices".

The repository contains a simulator for decentralized federated learning over a peer-to-peer graph, the DeCAN method, its ablations, eight baselines and the Dense reference.

## Requirements and installation

The code was run with Python 3.10 and one NVIDIA GPU. It also runs on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run all commands below from the repository root.

## Datasets

Download the datasets from their official sources and extract them under `data/raw/`.

| Dataset | Source | File |
|---|---|---|
| KU-HAR | https://data.mendeley.com/datasets/45f952y38r/5 | `2.Trimmed_interpolated_data.zip` |
| WESAD | https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection | `WESAD.zip` |
| PAMAP2 | https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring | `pamap2+physical+activity+monitoring.zip`, which contains `PAMAP2_Dataset.zip` |

Expected layout:

```
data/
  raw/
    kuhar/    class folders 0.Stand ... 17.Table-tennis with CSV files
    wesad/    WESAD/S2/S2.pkl ... WESAD/S17/S17.pkl
    pamap2/   PAMAP2_Dataset/Protocol/subject101.dat ... subject108.dat
  processed/  written by the preprocessing scripts
  partitions/ written at the first run of each setting
```

The class folders of KU-HAR may also be inside a `Trimmed_interpolated_data` folder.

## Preprocessing

```bash
python scripts/preprocess_kuhar.py
python scripts/preprocess_wesad.py
python scripts/preprocess_pamap2.py
```

## Running one method

```bash
python scripts/run.py --config configs/main.yaml --dataset kuhar --method decan --seed 0
```

`--dataset` is `kuhar`, `wesad` or `pamap2`. `--method` is one of the following keys.

| Key | Method |
|---|---|
| `decan` | DeCAN |
| `decan_no_consensus` | DeCAN w/o consensus (alpha = 1) |
| `dense` | Dense, full width without a FLOPs budget |
| `heterofl` | HeteroFL |
| `fjord` | FjORD |
| `fedrolex` | FedRolex |
| `fiarse` | FIARSE |
| `dispfl` | DisPFL |
| `fedbn` | FedBN |
| `groupnorm` | GroupNorm |
| `sentryfuse` | SentryFuse-style pruning of the trained Dense models |
| `decan_alpha0` | DeCAN with alpha = 0 |
| `decan_local_alpha` | alpha selected on the validation buffer of the node only |
| `decan_oracle_avg` | exact network average instead of consensus |
| `decan_no_tracking` | one-hop neighbor average without tracking |
| `decan_no_second_moment` | consensus on the first moment only |
| `decan_dense`, `decan_heterofl`, `decan_fjord` | DeCAN on top of Dense, HeteroFL and FjORD |

`sentryfuse` requires a completed `dense` run with the same configuration, dataset and seed:

```bash
python scripts/run.py --config configs/main.yaml --dataset kuhar --method dense --seed 0
python scripts/run.py --config configs/main.yaml --dataset kuhar --method sentryfuse --seed 0
```

Settings are changed with `--set`, for example `--set num_nodes=50`, `--set eta=0.1` or `--set train.rounds=10`. `eta` is the concentration of the Dirichlet label partition and `rho` is the fraction of nodes that lack one modality. Run `python scripts/run.py --help` for all options.

During training, each modality has an auxiliary linear classifier on its embedding, trained with cross-entropy on detached features. These classifiers are not used for prediction, are excluded from model size and FLOPs, and are included in the communication cost because they are exchanged with the model parameters.

GPU runs with the same seed can differ slightly. `--deterministic` selects deterministic convolution kernels.

## Reproducing the experiments

```bash
bash scripts/run_experiments.sh main
bash scripts/run_experiments.sh ablation
bash scripts/run_experiments.sh robustness
```

`robustness` runs `robustness_eta`, `robustness_rho`, `robustness_num_nodes` and `robustness_topology`, which can also be run separately. `-j 4` starts four runs in parallel. Completed runs are skipped and interrupted runs are resumed.

The ablation does not repeat `decan` and `decan_no_consensus`, and the robustness experiments do not repeat the default setting. These reference results come from `main`.

## Results

Each run writes to `results/<experiment>/<dataset>/<setting>/<method>/seed<seed>/`:

- `metrics.json`: metrics after the last round
- `round_metrics.csv`, `node_round_metrics.csv`: metrics per round
- `config.yaml`, `log.txt`

Communication is reported per node and round. `comm_mb` covers the model parameters that are sent, without parameters that stay local, `statistics_comm_mb` covers the moments and scores exchanged by DeCAN, and `total_comm_mb` is their sum. The statistics cost is not defined for `decan_oracle_avg`.

Tables and figures:

```bash
python scripts/summarize.py main
python scripts/make_figures.py
```

`summarize.py` writes CSV tables to the folder of each setting. `make_figures.py` plots the convergence curves and the communication trade-off of the main experiment to `figures/`.

## License

MIT. See [LICENSE](LICENSE).
