import argparse

from decan.config import load_config, resolve_paths
from decan.data.preprocessing import preprocess


def main():
    parser = argparse.ArgumentParser(description="Window, split and normalize the PAMAP2 recordings.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", help="data directory (default: paths.data)")
    parser.add_argument("--overwrite", action="store_true", help="rebuild existing processed files")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_dir:
        config["paths"]["data"] = args.data_dir
    preprocess("pamap2", config, resolve_paths(config), args.overwrite)


if __name__ == "__main__":
    main()
