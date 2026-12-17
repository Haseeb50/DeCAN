import argparse
import json
import shlex
import shutil
import traceback

import yaml

from decan.config import apply_overrides, format_value, load_config, parse_overrides, run_directory
from decan.data.datasets import DATASETS
from decan.methods import METHODS, build_method
from decan.simulator import Simulator
from decan.utils.device import configure_backend, default_device
from decan.utils.logging import run_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate one method on one dataset.")
    parser.add_argument("--config", default="configs/default.yaml", help="experiment configuration file")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override num_nodes, eta, rho, topology, lr0 or <group>.<key>")
    parser.add_argument("--data-dir", help="data directory (default: paths.data)")
    parser.add_argument("--results-dir", help="output directory (default: paths.results)")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--deterministic", action="store_true", help="use deterministic convolution kernels")
    parser.add_argument("--list", action="store_true", help="print the arguments of every run in the configuration")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true", help="delete an existing run and start again")
    mode.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    mode.add_argument("--skip-completed", action="store_true",
                      help="skip a completed run and resume an interrupted one")
    args = parser.parse_args()
    if not args.list and (args.dataset is None or args.method is None):
        parser.error("--dataset and --method are required")
    return args


def list_runs(config, config_path):
    for group in config["runs"]:
        for dataset in group["datasets"]:
            for setting in group.get("settings", [{}]):
                for seed in group["seeds"]:
                    for method in group["methods"]:
                        command = ["--config", config_path, "--dataset", dataset, "--method", method,
                                   "--seed", str(seed)]
                        for key, value in setting.items():
                            command += ["--set", f"{key}={format_value(value)}"]
                        print(shlex.join(command))


def prepare_run_directory(run_dir, args):
    checkpoint = run_dir / "checkpoint.pt"
    resume = args.resume or (args.skip_completed and checkpoint.exists())
    if resume and not checkpoint.exists():
        raise SystemExit(f"{checkpoint} does not exist")
    if run_dir.exists() and not resume:
        if not args.overwrite and not args.skip_completed:
            raise SystemExit(f"{run_dir} exists; pass --overwrite, --resume or --skip-completed")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return resume


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.data_dir:
        config["paths"]["data"] = args.data_dir
    if args.results_dir:
        config["paths"]["results"] = args.results_dir
    if args.list:
        list_runs(config, args.config)
        return
    overrides = parse_overrides(args.set)
    config = apply_overrides(config, args.dataset, overrides)
    run_dir = run_directory(config, args.dataset, args.method, args.seed, overrides)
    if args.skip_completed and (run_dir / "metrics.json").exists():
        f1 = json.loads((run_dir / "metrics.json").read_text())["q"]["0"]["test_f1"]
        print(f"{run_dir} is complete (test_f1 {f1:.4f})")
        return
    resume = prepare_run_directory(run_dir, args)
    with open(run_dir / "config.yaml", "w") as file:
        yaml.safe_dump({key: value for key, value in config.items() if key != "runs"}, file, sort_keys=False)
    configure_backend(args.deterministic)
    logger = run_logger(run_dir)
    logger.info(f"{args.method} on {args.dataset}, seed {args.seed}, device {args.device}, output {run_dir}")
    try:
        method = build_method(config, args.method)
        Simulator(config, args.dataset, method, args.seed, run_dir, args.device, logger).run(resume=resume)
    except Exception:
        logger.error(traceback.format_exc())
        raise SystemExit(1)


if __name__ == "__main__":
    main()
