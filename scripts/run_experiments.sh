#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
usage: run_experiments.sh [-h] [-j JOBS] EXPERIMENT [RUN_ARGS ...]

experiments: main ablation robustness_eta robustness_rho robustness_num_nodes robustness_topology
             robustness (all four robustness experiments), all

options:
  -h, --help   show this message and exit
  -j JOBS      number of parallel runs (default: 1)

RUN_ARGS are passed to scripts/run.py, for example --device cpu.
Completed runs are skipped and interrupted runs are resumed.
USAGE
}

jobs=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        -j) jobs="$2"; shift 2 ;;
        *) break ;;
    esac
done
if [[ $# -eq 0 ]]; then
    usage >&2
    exit 2
fi

experiment="$1"
shift
robustness=(robustness_eta robustness_rho robustness_num_nodes robustness_topology)
case "$experiment" in
    all) experiments=(main ablation "${robustness[@]}") ;;
    robustness) experiments=("${robustness[@]}") ;;
    main|ablation|robustness_eta|robustness_rho|robustness_num_nodes|robustness_topology)
        experiments=("$experiment") ;;
    *) echo "unknown experiment: $experiment" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."

run_all() {
    xargs -r -P "$jobs" -L 1 python scripts/run.py --skip-completed "$@"
}

for name in "${experiments[@]}"; do
    runs="$(python scripts/run.py --config "configs/$name.yaml" --list)"
    { grep -v -- "--method sentryfuse" <<< "$runs" || true; } | run_all "$@"
    { grep -- "--method sentryfuse" <<< "$runs" || true; } | run_all "$@"
done
